"""
TicketAI — Flask backend
Serves the ML model predictions via REST API.

Run: python server.py
Serves: http://localhost:5001
"""
import os, re, string, pickle, json, logging
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
app = Flask(__name__, static_folder='.')
CORS(app)

# ─── Load model ───────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

try:
    with open(os.path.join(BASE, 'model.pkl'), 'rb') as f:
        MODEL = pickle.load(f)
    with open(os.path.join(BASE, 'vectorizer.pkl'), 'rb') as f:
        VECTORIZER = pickle.load(f)
    logging.info('✅  Model & vectorizer loaded')
    MODEL_READY = True
except Exception as e:
    logging.warning(f'⚠️  Could not load model: {e}  — using fallback scorer')
    MODEL = None
    VECTORIZER = None
    MODEL_READY = False

# ─── NLP helpers ─────────────────────────────────────────────────
NEGATION = {"not","no","never","cant","wont","cannot","dont","isnt","didnt","doesnt","wasnt"}

def clean_text(text):
    text = re.sub(r'@\w+|http\S+|www\S+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        sw  = set(stopwords.words('english')) - NEGATION
        lem = WordNetLemmatizer()
        return ' '.join(lem.lemmatize(w) for w in text.split()
                        if w not in sw and w not in string.punctuation and len(w) > 1)
    except Exception:
        return ' '.join(w for w in text.split() if len(w) > 1)

HIGH_KW = {
    'account hacked':4,'unauthorized':5,'fraud':5,'scam':5,'stolen':4,'locked out':4,
    'blocked':3,'charged twice':5,'double charged':5,'wrong charge':4,'refund':4,
    'money missing':5,'payment failed':4,'never arrived':4,'not working':3,'outage':5,
    'crash':4,'broken':3,'error':2,'failed':3,'failure':3,'unacceptable':4,'furious':5,
    'disgusted':5,'angry':4,'worst':4,'terrible':4,'horrible':4,'awful':4,'never again':5,
    'lawsuit':5,'legal action':5,'asap':3,'immediately':3,'urgent':4,'emergency':5,
    'right now':3,'complaint':3,'cancel':3,'escalate':4,'supervisor':4,'manager':3,
    'security breach':5,'hack':4,'compromised':4,'system down':4,'data loss':5,
}
MEDIUM_KW = {
    'issue':2,'problem':2,'trouble':2,'difficulty':2,'delayed':2,'delay':2,'slow':2,
    'late':2,'waiting':2,'still waiting':3,'no response':3,'help':1,'support':1,
    'question':1,'not happy':2,'disappointed':2,'frustrated':3,'wrong':2,'incorrect':2,'missing':2,
}

def urgency_score(text):
    t = text.lower(); score = 0
    for kw, w in HIGH_KW.items():
        if kw in t: score += w * 2
    for kw, w in MEDIUM_KW.items():
        if kw in t: score += w
    score += sum(1 for word in text.split() if word.isupper() and len(word) > 1) * 1.5
    score += text.count('!')
    return round(score, 2)

def fallback_predict(text):
    """Rule-based fallback when model.pkl is not available."""
    score = urgency_score(text)
    if score >= 8: p = 'High'
    elif score >= 3: p = 'Medium'
    else: p = 'Low'
    conf = min(0.92, 0.50 + score * 0.04)
    return p, round(conf, 3), 'Rule-based fallback'

def model_predict(text):
    from scipy.sparse import hstack, csr_matrix
    import numpy as np
    import pandas as pd

    cleaned = clean_text(text)
    tf = VECTORIZER.transform([cleaned])

    # Build the same extra features used during training
    text_series = pd.Series([text])
    extra = pd.DataFrame()
    extra['char_count']     = text_series.str.len()
    extra['word_count']     = text_series.str.split().str.len()
    extra['exclamation']    = text_series.str.count('!')
    extra['caps_words']     = text_series.apply(lambda t: sum(1 for w in str(t).split() if w.isupper() and len(w) > 1))
    extra['negation_count'] = text_series.apply(lambda t: sum(1 for w in str(t).lower().split() if w in NEGATION))

    X = hstack([tf, csr_matrix(extra.values.astype(float))])

    n_diff = MODEL.n_features_in_ - X.shape[1]
    if n_diff > 0:
        X = hstack([X, csr_matrix((1, n_diff))])

    proba   = MODEL.predict_proba(X)[0]
    classes = MODEL.classes_
    idx     = int(np.argmax(proba))
    return classes[idx], round(float(proba[idx]), 3), 'ML Model'

# ─── Routes ───────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('.', 'ticketai.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get('text') or '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    try:
        if MODEL_READY:
            priority, confidence, source = model_predict(text)
        else:
            priority, confidence, source = fallback_predict(text)
    except Exception as e:
        logging.error(f'Prediction error: {e}')
        priority, confidence, source = fallback_predict(text)

    u = min(10, round(urgency_score(text) / 2) + (3 if priority=='High' else 1 if priority=='Medium' else 0))
    action_map = {
        'High':   'Escalate to senior support agent immediately.',
        'Medium': 'Assign to standard support queue — respond within 4 hours.',
        'Low':    'Route to FAQ or chatbot for self-service resolution.',
    }

    return jsonify({
        'priority':           priority,
        'confidence':         confidence,
        'source':             source,
        'urgency_score':      int(min(u, 10)),
        'recommended_action': action_map[priority],
        'model_ready':        MODEL_READY,
    })

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_ready': MODEL_READY})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001, debug=False)
