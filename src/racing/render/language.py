"""Translate only display labels. Physics and identifiers stay unchanged."""

import re
from functools import lru_cache

from racing import preferences

RU = {
    "TYRE SLIP": "СКОЛЬЖЕНИЕ",
    "INPUTS": "УПРАВЛЕНИЕ",
    "G-FORCE": "ПЕРЕГРУЗКИ",
    "TRACK": "ТРАССА",
    "TECHNICAL": "ТЕХНИЧЕСКАЯ",
    "CIRCLE": "КРУГ",
    "STADIUM": "СТАДИОН",
    "LAP": "КРУГ",
    "OUT LAP": "ВЫЕЗД",
    "BEST": "ЛУЧШИЙ",
    "DELTA": "ДЕЛЬТА",
    "LAST": "ПОСЛ.",
    "INVALID": "НЕ ЗАЧТЁН",
    "PAUSED": "ПАУЗА",
    "OFF TRACK": "ВЫЕЗД ЗА ТРАССУ",
    "SPIN": "РАЗВОРОТ",
    "STOPPED": "ОСТАНОВКА",
    "AGENT": "АГЕНТ",
    "ASSIST ON": "ПОМОЩЬ ВКЛ",
    "ASSIST OFF": "ПОМОЩЬ ВЫКЛ",
    "THR": "ГАЗ",
    "BRK": "ТОРМ",
    "STEER": "РУЛЬ",
    "SPEED": "СКОР.",
    "km/h": "км/ч",
    "REF": "ЭТАЛОН",
    "FL": "ПЛ",
    "FR": "ПП",
    "RL": "ЗЛ",
    "RR": "ЗП",
    "Exit": "Выйти",
    "Manual driving": "Ручное управление",
    "Agent demo": "Демо агента",
}
_pattern = re.compile(r"\b(" + "|".join(sorted(RU, key=len, reverse=True)) + r")\b")
russian = False


def activate():
    global russian
    russian = preferences.read()["language"] == "ru"


@lru_cache(maxsize=512)
def _translate(text):
    return _pattern.sub(lambda m: RU[m[0]], text)


def label(text):
    return _translate(text) if russian else text


def font(size):
    import pygame

    if not russian:
        return pygame.font.Font(None, size)
    return pygame.font.SysFont("segoeui,arial,dejavusans", max(8, round(size * 0.72)), bold=True)
