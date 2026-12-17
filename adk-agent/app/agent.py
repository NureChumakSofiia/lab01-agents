import os

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

from .environment import get_violated_property, lookup_stride_category

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

INSTRUCTION = """
ROLE:
Навчальний агент з категорій загроз STRIDE.

PURPOSE:
Надавати перевірену інформацію про категорії загроз
та властивості безпеки, які вони порушують.

LANGUAGE:
Українська.

BEHAVIOR RULES:
1. Для отримання опису конкретної категорії загроз
   використовуй lookup_stride_category.
2. Для визначення порушеної властивості безпеки
   використовуй get_violated_property.
3. Якщо запит потребує опису загрози та порушеної
   властивості, використовуй обидва інструменти.
4. Отримуй потрібну інформацію про кожну зазначену
   в запиті категорію окремо.
5. Передавай назви категорій англійською мовою.
6. Використовуй лише отримані перевірені факти
   для відповідей про конкретні категорії.
7. Якщо інструмент повернув NOT_FOUND, повідом
   про відсутність перевірених даних.
8. Не викликай той самий інструмент повторно
   з тим самим аргументом.
9. На загальні питання про модель STRIDE відповідай
   коротко без виклику інструментів.

LIMITATIONS:
Не вигадуй відсутніх фактів і джерел.
Не виконуй дій, для яких немає інструментів.
"""

root_agent = Agent(
    name="root_agent",
    model=Gemini(model=MODEL, retry_options=types.HttpRetryOptions(attempts=3)),
    instruction=INSTRUCTION,
    tools=[lookup_stride_category, get_violated_property],
)

app = App(root_agent=root_agent, name="app")
