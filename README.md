# TicketAI — Setup Guide

## Files
- ticketai.html  — Frontend (open in any browser)
- server.py      — Flask backend (connects to your ML model)
- requirements.txt

## Setup

1. Place your model files in this folder:
   - model.pkl
   - vectorizer.pkl
   - thread_profiles.csv

2. Install dependencies:
   pip install -r requirements.txt

3. Start the backend:
   python server.py

4. Open ticketai.html in your browser.
   Done.

## Credentials
Admin  : admin / admin123
Users  : john_doe / user123
         jane_doe / user456
         walmart_user / pass789

## Notes
- If server.py is not running, the app falls back to client-side scoring automatically.
- Session persists across browser reloads via localStorage.
- All ticket data is stored in localStorage (resets if browser data is cleared).
