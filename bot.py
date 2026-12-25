import asyncio
import os
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import Message
from dotenv import load_dotenv

from rag_service import add_document, query_rag

load_dotenv()

bot = Bot(token=os.getenv("TELEGRAM_TOKEN"))
dp = Dispatcher()


@dp.message(Command("start"))
async def start_cmd(message: Message):
    await message.answer(
        "Привет! Я бот для поиска по учебным инструкциям.\n\n"
        "1. Отправьте файл TXT или PDF.\n"
        "2. Задайте вопрос — я найду ответ."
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