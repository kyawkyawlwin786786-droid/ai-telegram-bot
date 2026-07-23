import os
import requests
from google import genai

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def send_telegram_message(message_text):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message_text,
        "parse_mode": "Markdown"
    }
    return requests.post(url, json=payload).json()

def run_ai_analysis():
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="ယနေ့အတွက် အနှစ်ချုပ် Data များကို AI analysis လုပ်ပြီး သတင်းပေးပို့ပါ။",
    )
    return response.text

if __name__ == "__main__":
    print("AI Analysis ပြုလုပ်နေပါသည်...")
    result = run_ai_analysis()
    text = f"🤖 **AI Daily Report**\n\n{result}"
    send_telegram_message(text)
    print("Telegram သို့ ပို့ပြီးပါပြီ!")
