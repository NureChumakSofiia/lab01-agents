"""Перевірені відомості про категорії загроз STRIDE.

Джерела:
https://learn.microsoft.com/en-us/azure/security/develop/threat-modeling-tool-threats
https://learn.microsoft.com/en-us/archive/msdn-magazine/2008/july/security-briefs-reinvigorate-your-threat-modeling-process
"""

STRIDE = {
    "spoofing": {
        "description": "Видавання себе за іншого користувача або систему.",
        "property": "Автентифікація (Authentication)",
    },
    "tampering": {
        "description": "Несанкціонована модифікація даних або програмного коду.",
        "property": "Цілісність (Integrity)",
    },
    "repudiation": {
        "description": "Заперечення факту виконання певної дії за відсутності достатніх доказів.",
        "property": "Невідмовність (Non-repudiation)",
    },
    "information disclosure": {
        "description": "Розкриття інформації особам, які не мають права доступу до неї.",
        "property": "Конфіденційність (Confidentiality)",
    },
    "denial of service": {
        "description": "Порушення або обмеження доступу легітимних користувачів до системи чи її ресурсів.",
        "property": "Доступність (Availability)",
    },
    "elevation of privilege": {
        "description": "Отримання прав або можливостей, на які користувач не має дозволу.",
        "property": "Авторизація (Authorization)",
    },
}


def normalize(category: str) -> str:
    return " ".join(category.casefold().split())


def lookup_stride_category(category: str) -> str:
    """Повертає опис зазначеної категорії загроз STRIDE."""
    key = normalize(category)
    record = STRIDE.get(key)

    if record is None:
        return f"NOT_FOUND: {category}"

    return f"{key}: {record['description']}"


def get_violated_property(category: str) -> str:
    """Повертає властивість безпеки, яку порушує зазначена загроза STRIDE."""
    key = normalize(category)
    record = STRIDE.get(key)

    if record is None:
        return f"NOT_FOUND: {category}"

    return f"{key}: {record['property']}"
