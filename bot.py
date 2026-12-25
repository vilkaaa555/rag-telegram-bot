import asyncio
import os
import requests
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import Message
from dotenv import load_dotenv

from rag_service import add_document, query_rag, collection, get_gigachat_token

load_dotenv()

bot = Bot(token=os.getenv("TELEGRAM_TOKEN"))
dp = Dispatcher()


@dp.message(Command("start"))
async def start_cmd(message: Message):
    await message.answer(
        "Привет! Я бот для поиска по учебным инструкциям.\n\n"
        "1. Отправьте файл TXT или PDF.\n"
        "2. Задайте вопрос — я найду ответ.\n"
        "3. /summary — краткий пересказ загруженных документов.\n"
        "4. /help — справка."
    )


@dp.message(Command("help"))
async def help_cmd(message: Message):
    await message.answer(
        "Справка по боту:\n\n"
        "• /start — запустить бота\n"
        "• /summary — краткий пересказ загруженных документов\n"
        "• /help — эта справка\n"
        "• Отправьте файл TXT или PDF, затем задайте вопрос — я найду ответ в документах.\n"
        "• Если ответа в документах нет — я сообщу об этом."
    )


@dp.message(F.document)
async def handle_document(message: Message):
    doc = message.document
    if not doc.file_name.lower().endswith((".txt", ".pdf")):
        await message.answer("Пожалуйста, отправьте файл TXT или PDF.")
        return

    os.makedirs("tmp", exist_ok=True)
    file_path = os.path.join("tmp", doc.file_name)
    await bot.download(doc, destination=file_path)

    try:
        chunks = await asyncio.to_thread(add_document, file_path)
        await message.answer(f"✅ Документ «{doc.file_name}» загружен. Фрагментов: {chunks}.")
    except Exception as e:
        await message.answer(f"Ошибка при обработке: {e}")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


@dp.message(Command("summary"))
async def summary_cmd(message: Message):
    try:
        all_docs = collection.get()
        if not all_docs["documents"]:
            await message.answer("Документы ещё не загружены. Сначала отправьте файл TXT или PDF.")
            return

        docs_by_name = {}
        for doc, meta in zip(all_docs["documents"], all_docs["metadatas"]):
            name = meta.get("document", "без имени")
            docs_by_name.setdefault(name, []).append(doc)

        for name, chunks in docs_by_name.items():
            text = "\n".join(chunks)[:6000]
            prompt = f"Сделай краткий пересказ документа «{name}» в 3–5 предложениях:\n\n{text}"
            token = get_gigachat_token()
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {token}"
            }
            payload = {
                "model": "GigaChat",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2
            }
            response = requests.post(
                "https://gigachat.devices.sberbank.ru/api/v1/chat/completions",
                headers=headers,
                json=payload,
                verify=False,
                timeout=60
            )
            response.raise_for_status()
            summary = response.json()["choices"][0]["message"]["content"].strip()
            await message.answer(f"📄 Краткий пересказ «{name}»:\n\n{summary}")
    except Exception as e:
        await message.answer(f"Ошибка при пересказе: {e}")


@dp.message(F.text)
async def handle_text(message: Message):
    await message.answer("🔍 Ищу ответ...")
    try:
        answer = await asyncio.to_thread(query_rag, message.text)
        await message.answer(answer)
    except Exception as e:
        await message.answer(f"Ошибка при поиске: {e}")


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())