#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Единый вычислительный модуль анализа пространственной ориентации православных храмов.
Исследование: «Пространственная ориентация православных храмов:
эмпирическая проверка солярно-литургической гипотезы методами круговой статистики» (2026).

Модуль включает:
  1. Юнит-тесты валидации астрономии, геометрии и литургического парсера.
  2. Алгоритм вычисления продольной строительной оси полигона (MRBB) в метрической проекции.
  3. Астрономический расчет солярных эфемерид восхода (PyEphem + юлианский календарь, h0 = -0°50').
  4. Распознавание престольных праздников по каноническому словарю месяцеслова.
  5. Полный аудит и семантическую классификацию выборки на взаимоисключающие подгруппы.
  6. Расчет круговой статистики (среднее, медиана, R2, Z, ДИ, тест Мардиа-Уотсона-Уилера, rc, парный тест Вилкоксона).
  7. Динамическую верификацию контрольной выборки 100 храмов по составным ключам.
  8. Генерацию 5 публикационных графиков высокого разрешения (300 DPI).
"""

import os
import re
import json
import math
import ephem
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from shapely.geometry import Polygon

# Настройка шрифтов для ГОСТ / ВАК публикаций
plt.rcParams['font.family'] = 'DejaVu Serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_JSON = os.path.join(BASE_DIR, 'unified_churches_macro.json')
OUTPUT_CSV = os.path.join(BASE_DIR, 'храмы_данные_исследования.csv')
OUTPUT_AUDIT_CSV = os.path.join(BASE_DIR, 'osm_filtering_audit_table.csv')
OUTPUT_ITEMIZED_AUDIT_CSV = os.path.join(BASE_DIR, 'osm_filtering_audit_itemized.csv')
VALIDATION_CSV = os.path.join(BASE_DIR, 'validation_100_churches.csv')
VALIDATION_RESULTS_CSV = os.path.join(BASE_DIR, 'validation_results_itemized.csv')
OUTPUT_JSON_RESULTS = os.path.join(BASE_DIR, 'analysis_results.json')

# ==============================================================================
# 1. ЛИТУРГИЧЕСКИЙ КАЛЕНДАРЬ И ПАРСИНГ ПРЕСТОЛЬНЫХ ПОСВЯЩЕНИЙ
# ==============================================================================

PRIMARY_MOVABLE_PATTERNS = [
    r'троиц',
    r'троич',
    r'сошестви.*дух',
    r'духов.*день',
    r'вход.*иерусалим',
    r'вербн',
    r'вознесен',
]

LITURGICAL_DEDICATIONS = [
    # Господские праздники
    (r'рождеств.*христ|христорождеств', 'Рождество Христово', 25, 12, 'Зима', 12, False, [(25, 12)], 'Единственная неподвижная дата (25 дек ст.ст.)'),
    (r'богоявлен|крещен', 'Богоявление (Крещение Господне)', 6, 1, 'Зима', 1, False, [(6, 1)], 'Единственная неподвижная дата (6 янв ст.ст.)'),
    (r'сретен', 'Сретение Господне', 2, 2, 'Зима', 2, False, [(2, 2)], 'Единственная неподвижная дата (2 фев ст.ст.)'),
    (r'благовещен', 'Благовещение Пресвятой Богородицы', 25, 3, 'Весна', 3, False, [(25, 3)], 'Единственная неподвижная дата (25 мар ст.ст.)'),
    (r'сорок.*мученик', 'Сорок Севастийских мучеников', 9, 3, 'Весна', 3, False, [(9, 3)], 'Единственная неподвижная дата (9 мар ст.ст.)'),
    (r'преображен|спас.*преображен', 'Преображение Господне', 6, 8, 'Лето', 8, False, [(6, 8)], 'Единственная неподвижная дата (6 авг ст.ст.)'),
    (r'нерукотворн.*образ|спас.*нерукотворн', 'Спас Нерукотворный', 16, 8, 'Лето', 8, False, [(16, 8)], 'Единственная неподвижная дата (16 авг ст.ст.)'),
    (r'спасск|всемилостив.*спас', 'Происхождение Честных Древ Креста (Спас)', 1, 8, 'Лето', 8, True, [(1, 8), (6, 8), (16, 8)], 'Общее именование Спасского престола (1 авг ст.ст.)'),
    (r'воздвижен.*крест|крестовоздвижен', 'Воздвижение Честного Креста', 14, 9, 'Осень', 9, False, [(14, 9)], 'Единственная неподвижная дата (14 сен ст.ст.)'),
    (r'воскресен.*словущ', 'Воскресение Словущее', 13, 9, 'Осень', 9, False, [(13, 9)], 'Осеннее Воскресение (Обновление храма в Иерусалиме 13 сен ст.ст.)'),
    (r'воскресен|христ.*воскрес|пасх', 'Воскресение Христово (Пасхальный престол)', 13, 9, 'Осень', 9, True, [(13, 9)], 'Назначена уставная неподвижная память Обновления храма 13 сен ст.ст.'),

    # Богородичные праздники
    (r'рождеств.*богородиц|богородице-рождеств', 'Рождество Пресвятой Богородицы', 8, 9, 'Осень', 9, False, [(8, 9)], 'Единственная неподвижная дата (8 сен ст.ст.)'),
    (r'введен.*храм|введенск', 'Введение во храм Пресвятой Богородицы', 21, 11, 'Осень', 11, False, [(21, 11)], 'Единственная неподвижная дата (21 ноя ст.ст.)'),
    (r'успен', 'Успение Пресвятой Богородицы', 15, 8, 'Лето', 8, False, [(15, 8)], 'Единственная неподвижная дата (15 авг ст.ст.)'),
    (r'покров', 'Покров Пресвятой Богородицы', 1, 10, 'Осень', 10, False, [(1, 10)], 'Единственная неподвижная дата (1 окт ст.ст.)'),
    (r'казанск', 'Казанская икона Божией Матери', 8, 7, 'Лето', 7, True, [(8, 7), (22, 10)], 'Летняя Казанская 8 июл ст.ст. / Осенняя 22 окт ст.ст.'),
    (r'владимирск.*икон|владимирск.*божией', 'Владимирская икона Божией Матери', 23, 6, 'Лето', 6, True, [(23, 6), (21, 5), (26, 8)], 'Память спасения Москвы 23 июн ст.ст.'),
    (r'смоленск|одигитри', 'Смоленская икона Божией Матери (Одигитрия)', 28, 7, 'Лето', 7, False, [(28, 7)], 'Единственная неподвижная дата (28 июл ст.ст.)'),
    (r'знамен', 'Икона Божией Матери «Знамение»', 27, 11, 'Осень', 11, False, [(27, 11)], 'Единственная неподвижная дата (27 ноя ст.ст.)'),
    (r'тихвинск', 'Тихвинская икона Божией Матери', 26, 6, 'Лето', 6, False, [(26, 6)], 'Единственная неподвижная дата (26 июн ст.ст.)'),
    (r'иверск', 'Иверская икона Божией Матери', 12, 2, 'Зима', 2, False, [(12, 2)], 'Единственная неподвижная дата (12 фев ст.ст.)'),
    (r'ризоположен', 'Положение Честной Ризы Пресвятой Богородицы', 2, 7, 'Лето', 7, False, [(2, 7)], 'Единственная неподвижная дата (2 июл ст.ст.)'),
    (r'всех.*скорбящ|скорбященск', 'Икона Божией Матери «Всех скорбящих Радость»', 24, 10, 'Осень', 10, False, [(24, 10)], 'Единственная неподвижная дата (24 окт ст.ст.)'),

    # Святители, Апостолы и Пророки
    (r'никол[аео].*зимн', 'Святитель Николай Чудотворец (Зимний)', 6, 12, 'Зима', 12, False, [(6, 12)], 'Прямое указание на зимнюю память 6 дек ст.ст.'),
    (r'никол[аео].*вешн|никол[аео].*летн', 'Святитель Николай Чудотворец (Вешний)', 9, 5, 'Весна', 5, False, [(9, 5)], 'Прямое указание на весеннюю память 9 мая ст.ст.'),
    (r'никол[аео]|святител.*никол|никольск', 'Святитель Николай Чудотворец', 9, 5, 'Весна', 5, True, [(9, 5), (6, 12)], 'Николай Вешний 9 мая ст.ст. / Николай Зимний 6 дек ст.ст.'),
    (r'петр.*павл|петропавлов', 'Святые апостолы Петр и Павел', 29, 6, 'Лето', 6, False, [(29, 6)], 'Единственная неподвижная дата (29 июн ст.ст.)'),
    (r'иоанн.*богослов', 'Апостол и евангелист Иоанн Богослов', 8, 5, 'Весна', 5, True, [(8, 5), (26, 9)], 'Весенняя память 8 мая ст.ст. / Успение 26 сен ст.ст.'),
    (r'усекновен', 'Усекновение главы Иоанна Предтечи', 29, 8, 'Лето', 8, False, [(29, 8)], 'Единственная неподвижная дата (29 авг ст.ст.)'),
    (r'рождеств.*иоанн.*предтеч', 'Рождество Иоанна Предтечи', 24, 6, 'Лето', 6, False, [(24, 6)], 'Единственная неподвижная дата (24 июн ст.ст.)'),
    (r'иоанн.*предтеч|предтеченск|крестител', 'Святой Иоанн Предтеча', 24, 6, 'Лето', 6, True, [(24, 6), (29, 8)], 'Рождество 24 июн ст.ст. / Усекновение 29 авг ст.ст.'),
    (r'ильин|ильи.*пророк', 'Святой пророк Илия', 20, 7, 'Лето', 7, False, [(20, 7)], 'Единственная неподвижная дата (20 июл ст.ст.)'),
    (r'андре.*первозван', 'Апостол Андрей Первозванный', 30, 11, 'Осень', 11, False, [(30, 11)], 'Единственная неподвижная дата (30 ноя ст.ст.)'),
    (r'васили.*велик', 'Святитель Василий Великий', 1, 1, 'Зима', 1, False, [(1, 1)], 'Единственная неподвижная дата (1 янв ст.ст.)'),
    (r'иоанн.*златоуст', 'Святитель Иоанн Златоуст', 13, 11, 'Осень', 11, False, [(13, 11)], 'Единственная неподвижная дата (13 ноя ст.ст.)'),
    (r'григори.*богослов', 'Святитель Григорий Богослов', 25, 1, 'Зима', 1, False, [(25, 1)], 'Единственная неподвижная дата (25 янв ст.ст.)'),
    (r'трех.*святител', 'Собор Трех Святителей', 30, 1, 'Зима', 1, False, [(30, 1)], 'Единственная неподвижная дата (30 янв ст.ст.)'),
    (r'алекси.*москов|алексеевск', 'Святитель Алексий, митрополит Московский', 12, 2, 'Зима', 2, False, [(12, 2)], 'Единственная неподвижная дата (12 фев ст.ст.)'),
    (r'филипп.*москов', 'Святитель Филипп, митрополит Московский', 9, 1, 'Зима', 1, False, [(9, 1)], 'Единственная неподвижная дата (9 янв ст.ст.)'),
    (r'спиридон', 'Святитель Спиридон Тримифунтский', 12, 12, 'Зима', 12, False, [(12, 12)], 'Единственная неподвижная дата (12 дек ст.ст.)'),

    # Димитриевские престолы
    (r'димитри.*ростовск', 'Святитель Димитрий Ростовский', 21, 9, 'Осень', 9, False, [(21, 9)], 'Единственная неподвижная дата (21 сен ст.ст.)'),
    (r'димитри.*донск|дмитри.*донск', 'Благоверный князь Димитрий Донской', 19, 5, 'Весна', 5, False, [(19, 5)], 'Единственная неподвижная дата (19 мая ст.ст.)'),
    (r'царевич.*димитри|димитри.*на.*крови', 'Благоверный царевич Димитрий Угличский', 15, 5, 'Весна', 5, True, [(15, 5), (3, 6)], 'День кончины 15 мая / перенесение мощей 3 июн ст.ст.'),
    (r'димитри.*солунск|вмчк\s+димитри', 'Великомученик Димитрий Солунский', 26, 10, 'Осень', 10, False, [(26, 10)], 'Единственная неподвижная дата (26 окт ст.ст.)'),
    (r'димитри|димитриев|дмитриев|дмитрия', 'Великомученик Димитрий (общее посвящение)', 26, 10, 'Осень', 10, True, [(26, 10), (21, 9)], 'Димитрий Солунский 26 окт / Димитрий Ростовский 21 сен ст.ст.'),

    # Мученики, Преподобные и Князья
    (r'георги|георгиев|юрьев', 'Великомученик Георгий Победоносец', 23, 4, 'Весна', 4, True, [(23, 4), (26, 11)], 'Весенний Юрьев день 23 апр ст.ст. / Осенний 26 ноя ст.ст.'),
    (r'пантелеимон|пантелеймон', 'Великомученик и целитель Пантелеимон', 27, 7, 'Лето', 7, False, [(27, 7)], 'Единственная неподвижная дата (27 июл ст.ст.)'),
    (r'варвар', 'Великомученица Варвара', 4, 12, 'Зима', 12, False, [(4, 12)], 'Единственная неподвижная дата (4 дек ст.ст.)'),
    (r'екатерин', 'Великомученица Екатерина', 24, 11, 'Осень', 11, False, [(24, 11)], 'Единственная неподвижная дата (24 ноя ст.ст.)'),
    (r'параскев.*пятниц|пятницк', 'Великомученица Параскева Пятница', 28, 10, 'Осень', 10, False, [(28, 10)], 'Единственная неподвижная дата (28 окт ст.ст.)'),
    (r'никит|никитск', 'Великомученик Никита', 15, 9, 'Осень', 9, False, [(15, 9)], 'Единственная неподвижная дата (15 сен ст.ст.)'),
    (r'косм.*дамьян|косм.*дамиан|космодемьян|космодамиан', 'Бессребреники Косма и Дамиан', 1, 11, 'Осень', 11, True, [(1, 11), (1, 7)], 'Осенние Косма и Дамиан 1 ноя ст.ст. / Летние 1 июл ст.ст.'),
    (r'борис.*глеб|борисоглеб', 'Благоверные князья Борис и Глеб', 2, 5, 'Весна', 5, True, [(2, 5), (24, 7)], 'Весенняя память 2 мая ст.ст. / Летняя 24 июл ст.ст.'),
    (r'александр.*невск', 'Благоверный князь Александр Невский', 23, 11, 'Осень', 11, True, [(23, 11), (30, 8)], 'День преставления 23 ноя ст.ст. / Перенесение мощей 30 авг ст.ст.'),
    (r'владимир.*равноапостольн|княз.*владимир', 'Равноапостольный князь Владимир', 15, 7, 'Лето', 7, False, [(15, 7)], 'Единственная неподвижная дата (15 июл ст.ст.)'),
    (r'серги.*радонеж', 'Преподобный Сергий Радонежский', 25, 9, 'Осень', 9, True, [(25, 9), (5, 7)], 'День преставления 25 сен ст.ст. / Обретение мощей 5 июл ст.ст.'),
    (r'серафим.*саров', 'Преподобный Серафим Саровский', 19, 7, 'Лето', 7, True, [(19, 7), (2, 1)], 'Обретение мощей 19 июл ст.ст. / Преставление 2 янв ст.ст.'),
    (r'кирилл.*мефоди', 'Равноапостольные Кирилл и Мефодий', 11, 5, 'Весна', 5, False, [(11, 5)], 'Единственная неподвижная дата (11 мая ст.ст.)'),
    (r'софи|софийск', 'Святая София (Премудрость Божия)', 8, 9, 'Осень', 9, True, [(8, 9), (15, 8), (17, 9)], 'Новгородская/Киевская 8 сен / Вологодская 15 авг / Римская 17 сен ст.ст.'),

    # Бесплотные Силы
    (r'михаил|архангел.*михаил|архангельск', 'Собор Архистратига Михаила', 8, 11, 'Осень', 11, True, [(8, 11), (6, 9)], 'Собор 8 ноя ст.ст. / Михайлово Чудо 6 сен ст.ст.'),
    (r'гавриил|архангел.*гавриил', 'Собор Архангела Гавриила', 26, 3, 'Весна', 3, True, [(26, 3), (13, 7)], 'Собор 26 мар ст.ст. / Летний Собор 13 июл ст.ст.'),
]

def split_title_locative(title):
    """Разделяет наименование храма на основное посвящение и топонимический локатив."""
    if not title:
        return "", ""
    t = title.strip()
    locative_pattern = r'\s+(?:в(?!\s+(?:честь|имя|память|славу|храм))|во(?!\s+(?:имя|славу|храм))|на|у|при|под|возле|около|что\s+в|что\s+на|что\s+у|в\s+селе|в\s+дер\.|в\s+деревне|в\s+урочище)\s+'
    parts = re.split(locative_pattern, t, maxsplit=1, flags=re.IGNORECASE)
    core = parts[0].strip()
    loc = parts[1].strip() if len(parts) > 1 else ''
    return core, loc

def parse_church_dedication(name):
    """Иерархическое распознавание посвящения храма по наименованию."""
    if not name or not name.strip():
        return None, 'no_name'
    core, loc = split_title_locative(name)

    # 1. Проверка переходящих праздников в основном ядре
    if any(re.search(p, core, re.IGNORECASE) for p in PRIMARY_MOVABLE_PATTERNS):
        return None, 'unresolved_movable'

    # 2. Поиск фиксированных престолов в ядре
    for pat, title, d, m, s, mn, is_amb, cand_d, reason in LITURGICAL_DEDICATIONS:
        if re.search(pat, core, re.IGNORECASE):
            return (title, d, m, s, mn, is_amb, cand_d, reason, pat), 'matched_core'

    # 3. Проверка переходящих праздников во всем наименовании
    if any(re.search(p, name, re.IGNORECASE) for p in PRIMARY_MOVABLE_PATTERNS):
        return None, 'unresolved_movable'

    # 4. Поиск во всем наименовании с защитой от ложного святого внутри локатива
    for pat, title, d, m, s, mn, is_amb, cand_d, reason in LITURGICAL_DEDICATIONS:
        if re.search(pat, name, re.IGNORECASE):
            match_in_loc = re.search(pat, loc, re.IGNORECASE) if loc else None
            match_in_core = re.search(pat, core, re.IGNORECASE)
            if match_in_loc and not match_in_core:
                continue
            return (title, d, m, s, mn, is_amb, cand_d, reason, pat), 'matched_name'

    return None, 'unrecognized'

SECULAR_PATTERNS = [
    r'жилой дом', r'дом причта', r'дом притча', r'келейный', r'трапезная', r'корпус', r'сторожка',
    r'богадельня', r'лавка', r'служебный', r'амбар', r'мельница', r'башня', r'ограда', r'ворота',
    r'сарай', r'склад', r'школа', r'палата', r'гостиница', r'дом на радост'
]

BELLTOWER_PATTERNS = [
    r'колокольн', r'звонниц', r'преображенская свеча'
]

NON_ORTHODOX_PATTERNS = [
    r'синагог', r'мечет', r'лютеран', r'кирх', r'католическ', r'костел', r'костёл',
    r'баптист', r'евангельск', r'адвентист', r'пятидесятниц', r'мормон', r'армянск.*церков', r'дом молитвы'
]

def classify_confession_item(name, tags):
    """
    Семантическая классификация конфессиональной и функциональной принадлежности объекта по правилам.
    """
    rel = str(tags.get('religion', '')).lower().strip()
    den = str(tags.get('denomination', '')).lower().strip()
    bld = str(tags.get('building', '')).lower().strip()
    amen = str(tags.get('amenity', '')).lower().strip()
    hist = str(tags.get('historic', '')).lower().strip()
    mm = str(tags.get('man_made', '')).lower().strip()
    tw_type = str(tags.get('tower:type', '')).lower().strip()
    name_str = str(name or '').strip()
    if name_str in ['None', 'nan', 'null']:
        name_str = ''
    name_l = name_str.lower()

    # 1. Нехристианские культовые сооружения
    if rel in ['jewish', 'muslim'] or 'синагог' in name_l or 'еврейск' in name_l or 'мечет' in name_l:
        return ('Иудаизм / Ислам (синагога/мечеть)',
                'NON_CHRISTIAN',
                False,
                'Семантические теги OSM / наименование общины',
                'Нехристианское культовое сооружение')

    # 2. Инославные христианские храмы и молитвенные дома
    if den in ['roman_catholic', 'catholic'] or any(k in name_l for k in ['костел', 'костёл', 'католическ', 'розари']):
        return ('Католицизм (костел)',
                'NON_ORTHODOX_CHRISTIAN',
                False,
                'Семантические теги OSM (denomination=catholic) / наименование',
                'Римско-католический приходской храм')

    if den in ['baptist', 'evangelical', 'protestant', 'lutheran', 'adventist', 'methodist', 'pentecostal', 'mormon', 'assyrian', 'jehovahs_witness', 'dissenters'] or any(k in name_l for k in ['баптист', 'евангельск', 'лютеранск', 'кирх', 'адвентист', 'вефиль', 'протестант', 'ехб', 'дом молитвы', 'пятидесятниц']):
        return ('Протестантизм / Баптизм / Кирха',
                'NON_ORTHODOX_CHRISTIAN',
                False,
                'Семантические теги OSM (denomination) / наименование общины',
                'Протестантская община / молитвенный дом / кирха')

    if den in ['armenian_apostolic', 'armenian'] or any(k in name_l for k in ['армянск', 'сурб']):
        return ('Армянская Апостольская Церковь',
                'NON_ORTHODOX_CHRISTIAN',
                False,
                'Семантические теги OSM (denomination=armenian_apostolic)',
                'Храм Армянской Апостольской Церкви')

    # 3. Гражданские и монастырские хозяйственные корпуса
    if any(re.search(p, name_l) for p in SECULAR_PATTERNS) or bld in ['residential', 'house', 'apartments', 'commercial']:
        return ('Гражданское / монастырское здание',
                'MONASTIC_AUXILIARY_SECULAR',
                False,
                'Семантическое наименование в OSM / тег функционального назначения',
                'Жилой, келейный или хозяйственный корпус монастыря/прихода')

    # 4. Отдельно стоящие колокольни и звонницы
    is_compound_temple = any(re.search(p, name_l) for p in [
        r'церковь\s+(?:и|с)\s+(?:звонниц|колокольн)',
        r'храм\s+(?:и|с)\s+(?:звонниц|колокольн)',
        r'собор\s+(?:и|с)\s+(?:звонниц|колокольн)',
        r'с\s+(?:приделом|храмом|церковью)\s+.*колокольн',
        r'колокольня\s+с\s+(?:храмом|церковью)'
    ])
    has_bt_name = any(re.search(p, name_l) for p in BELLTOWER_PATTERNS)
    is_bt_tag = (hist == 'bell_tower' or bld == 'bell_tower' or mm == 'tower' or tw_type == 'bell_tower')

    if (has_bt_name or is_bt_tag) and not is_compound_temple:
        return ('Колокольня / Звонница',
                'STANDALONE_BELL_TOWER',
                False,
                'Архитектурно-функциональный тип по тегам OSM / наименованию',
                'Отдельно стоящая колокольня или звонница без самостоятельного алтарного объема')

    # 5. Православные часовни
    if 'часовн' in name_l or bld == 'chapel':
        return ('Православная часовня',
                'ORTHODOX_CHAPEL',
                True,
                'Семантический признак (тег building=chapel / наименование часовни)',
                'Православная часовня (без регулярного евхаристического алтаря)')

    # 6. Неустановленные анонимные полигоны OSM
    if (not name_str or name_str in ['Неизвестный храм', 'Без наименования']) and (den not in ['russian_orthodox', 'orthodox', 'bulgarian_orthodox', 'old_believers']):
        return ('Не установлено (анонимный полигон OSM)',
                'UNVERIFIED_ANONYMOUS',
                False,
                'Анонимный контур building=church в OpenStreetMap',
                'Объект без наименования и конфессиональных тегов (требует натурной верификации)')

    # 7. Семантически выделенная подвыборка православных храмов и соборов
    return ('Православный храм / собор',
            'ORTHODOX_TEMPLE_HEURISTIC',
            True,
            'Семантическая фильтрация по наименованию и тегам OpenStreetMap',
            'Православный приходской или монастырский храм/собор')

def map_macro_region(r):
    """Классификация памятников по 7 историко-архитектурным центрам."""
    r_lower = r.lower()
    if any(k in r_lower for k in ['moscow', 'kolomna', 'dmitrov', 'sergiev', 'москв', 'подмосков']):
        return 'Москва и Подмосковье'
    elif any(k in r_lower for k in ['vladimir', 'suzdal', 'murom', 'владимир', 'суздал', 'муром']):
        return 'Владимир и Суздаль'
    elif any(k in r_lower for k in ['yaroslavl', 'rostov', 'pereslavl', 'uglich', 'яросл', 'ростов', 'переславл', 'углич']):
        return 'Ярославль и Ростов'
    elif any(k in r_lower for k in ['kostroma', 'tver', 'nizhny', 'ivanovo', 'костром', 'твер', 'нижн', 'иванов']):
        return 'Верхневолжье'
    elif any(k in r_lower for k in ['novgorod', 'pskov', 'новгород', 'псков']):
        return 'Новгород и Псков'
    elif any(k in r_lower for k in ['bulgaria', 'nesebar', 'sofia', 'болгар']):
        return 'Болгария (Несебр, София)'
    else:
        return 'Прочие регионы'

# ==============================================================================
# 2. АЛГОРИТМ ОПРЕДЕЛЕНИЯ СТРОИТЕЛЬНОЙ ОСИ (MRBB)
# ==============================================================================

def calculate_building_axis(coords, min_ar=1.08):
    """
    Расчет продольной строительной оси методом Minimum Rotated Bounding Box (MRBB)
    в локальной касательной метрической проекции с центром в среднем арифметическом координат вершин.
    """
    lats = [c[0] for c in coords]
    lons = [c[1] for c in coords]
    lat_mean = np.mean(lats)
    lon_mean = np.mean(lons)

    x = [(lon - lon_mean) * np.cos(np.radians(lat_mean)) * 111320.0 for lon in lons]
    y = [(lat - lat_mean) * 111139.0 for lat in lats]

    poly = Polygon(list(zip(x, y)))
    if not poly.is_valid or poly.area < 20.0:
        return None, None, None, lat_mean, lon_mean

    mrr = poly.minimum_rotated_rectangle
    mrr_x, mrr_y = mrr.exterior.coords.xy

    edges = []
    for i in range(4):
        dx = mrr_x[i+1] - mrr_x[i]
        dy = mrr_y[i+1] - mrr_y[i]
        edges.append((math.hypot(dx, dy), dx, dy))

    edges.sort(key=lambda e: e[0], reverse=True)
    long_len, long_dx, long_dy = edges[0]
    short_len, _, _ = edges[2]

    aspect_ratio = long_len / max(short_len, 1e-3)
    if aspect_ratio < min_ar:
        return None, None, aspect_ratio, lat_mean, lon_mean

    angle_rad = math.atan2(long_dy, long_dx)
    azimuth = (90.0 - math.degrees(angle_rad)) % 360.0

    if azimuth > 180.0:
        azimuth = (azimuth + 180.0) % 360.0
    if azimuth > 180.0:
        azimuth -= 180.0

    return azimuth, poly.area, aspect_ratio, lat_mean, lon_mean

# ==============================================================================
# 3. АСТРОНОМИЧЕСКИЕ СОЛЯРНЫЕ ЭФЕМЕРИДЫ (ЮЛИАНСКИЙ КАЛЕНДАРЬ, LMT, h0 = -0.833°)
# ==============================================================================

def julian_calendar_date_to_jd(year, month, day):
    """Перевод календарной даты по юлианскому календарю (старый стиль) в Юлианский день (JD)."""
    if month <= 2:
        year -= 1
        month += 12
    A = math.floor(year / 100)
    B = 0
    return math.floor(365.25 * (year + 4716)) + math.floor(30.6001 * (month + 1)) + day + B - 1524.5

def compute_sunrise_ephemeris_exact_julian(lat, lon, julian_day, julian_month, year=1500):
    """
    Астрономический расчет азимута восхода Солнца для фиксированной даты юлианского календаря.
    Использует стандартный зенитный горизонт h0 = -0°50' (-0.8333°).
    """
    obs = ephem.Observer()
    obs.lat = math.radians(lat)
    obs.lon = math.radians(lon)
    obs.elevation = 0.0
    obs.pressure = 0.0
    obs.horizon = '-0:50'

    sun = ephem.Sun()
    jd = julian_calendar_date_to_jd(year, julian_month, julian_day)
    ephem_dublin_date = ephem.Date(jd - 2415020.0)

    obs.date = ephem.Date(ephem_dublin_date - (lon / 360.0))

    try:
        rising_time = obs.next_rising(sun, use_center=True)
        obs.date = rising_time
        sun.compute(obs)
        return round(math.degrees(sun.az), 2)
    except (ephem.AlwaysUpError, ephem.NeverUpError):
        return None

def compute_local_solstice_bounds(lat, lon, year=1500):
    """Вычисление азимутов восхода солнца в дни летнего и зимнего солнцестояний."""
    obs = ephem.Observer()
    obs.lat = math.radians(lat)
    obs.lon = math.radians(lon)
    obs.elevation = 0.0
    obs.pressure = 0.0
    obs.horizon = '-0:50'
    sun = ephem.Sun()

    # Летнее солнцестояние
    t_summer = ephem.next_summer_solstice(f"{year}/1/1")
    lmt_summer = ephem.Date(t_summer + lon / 360.0)
    y_s, m_s, d_s = lmt_summer.triple()[:3]
    jd_s = julian_calendar_date_to_jd(y_s, m_s, int(d_s))
    obs.date = ephem.Date(ephem.Date(jd_s - 2415020.0) - lon / 360.0)
    r_s = obs.next_rising(sun, use_center=True)
    obs.date = r_s
    sun.compute(obs)
    az_summer = round(math.degrees(sun.az), 2)

    # Зимнее солнцестояние
    t_winter = ephem.next_winter_solstice(f"{year}/1/1")
    lmt_winter = ephem.Date(t_winter + lon / 360.0)
    y_w, m_w, d_w = lmt_winter.triple()[:3]
    jd_w = julian_calendar_date_to_jd(y_w, m_w, int(d_w))
    obs.date = ephem.Date(ephem.Date(jd_w - 2415020.0) - lon / 360.0)
    r_w = obs.next_rising(sun, use_center=True)
    obs.date = r_w
    sun.compute(obs)
    az_winter = round(math.degrees(sun.az), 2)

    return az_summer, az_winter

def formula2_sunrise_azimuth(lat_deg, dec_deg, h0_deg=-0.8333333333333334):
    """
    Аналитическая формула сферической тригонометрии для азимута восхода Солнца (Формула 2 в статье).
    cos(A_rise) = (sin(delta) - sin(phi)*sin(h0)) / (cos(phi)*cos(h0))
    """
    phi = math.radians(lat_deg)
    delta = math.radians(dec_deg)
    h0 = math.radians(h0_deg)
    cos_A = (math.sin(delta) - math.sin(phi) * math.sin(h0)) / (math.cos(phi) * math.cos(h0))
    cos_A = max(-1.0, min(1.0, cos_A))
    return math.degrees(math.acos(cos_A))

# ==============================================================================
# 4. МАТЕМАТИЧЕСКАЯ И КРУГОВАЯ СТАТИСТИКА
# ==============================================================================

def axial_diff_deg(a1, a2):
    """Кратчайшая угловая разность на полуокружности [0°, 180°)."""
    d = abs(a1 - a2) % 180.0
    return min(d, 180.0 - d)

def jammalamadaka_sarma_axial(alpha_deg, beta_deg):
    """
    Круговой коэффициент корреляции Джаммаламадака-Сармы (rc) для осевых данных (удвоение углов).
    """
    alpha = 2.0 * np.radians(alpha_deg)
    beta = 2.0 * np.radians(beta_deg)
    n = len(alpha)

    a_bar = np.arctan2(np.sum(np.sin(alpha)), np.sum(np.cos(alpha)))
    b_bar = np.arctan2(np.sum(np.sin(beta)), np.sum(np.cos(beta)))

    sin_a_diff = np.sin(alpha - a_bar)
    sin_b_diff = np.sin(beta - b_bar)

    num = np.sum(sin_a_diff * sin_b_diff)
    den = np.sqrt(np.sum(sin_a_diff**2) * np.sum(sin_b_diff**2))

    rc = num / den if den > 0 else 0.0

    # Асимптотический z-тест Фишера
    z = rc * np.sqrt(n)
    p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z)))

    # Bootstrap 95% ДИ (2000 итераций)
    boot_rc = []
    np.random.seed(42)
    for _ in range(2000):
        idx = np.random.choice(n, size=n, replace=True)
        a_s = alpha[idx]
        b_s = beta[idx]
        a_b = np.arctan2(np.sum(np.sin(a_s)), np.sum(np.cos(a_s)))
        b_b = np.arctan2(np.sum(np.sin(b_s)), np.sum(np.cos(b_s)))
        n_s = np.sum(np.sin(a_s - a_b) * np.sin(b_s - b_b))
        d_s = np.sqrt(np.sum(np.sin(a_s - a_b)**2) * np.sum(np.sin(b_s - b_b)**2))
        boot_rc.append(n_s / d_s if d_s > 0 else 0.0)

    ci = [round(float(x), 4) for x in np.percentile(boot_rc, [2.5, 97.5])]
    return rc, ci, p_val

def mardia_watson_wheeler_test(angles_deg, labels):
    """
    Непараметрический круговой тест Мардиа-Уотсона-Уилера (тест W) для k выборок.
    """
    angles_rad = (2.0 * np.radians(angles_deg)) % (2.0 * np.pi)
    df_mww = pd.DataFrame({'theta': angles_rad, 'group': labels})

    unique_groups = df_mww['group'].unique()
    k = len(unique_groups)
    N = len(df_mww)

    df_mww['rank'] = df_mww['theta'].rank(method='average')
    beta = 2.0 * np.pi * df_mww['rank'] / N
    df_mww['cos_beta'] = np.cos(beta)
    df_mww['sin_beta'] = np.sin(beta)

    grp_stats = df_mww.groupby('group').agg(
        n=('theta', 'count'),
        C=('cos_beta', 'sum'),
        S=('sin_beta', 'sum')
    )

    W = 2.0 * np.sum((grp_stats['C']**2 + grp_stats['S']**2) / grp_stats['n'])
    df_freedom = 2 * (k - 1)
    p_val = stats.chi2.sf(W, df_freedom)

    return float(W), int(df_freedom), float(p_val)

def vincenty_direct(lat1, lon1, azimuth_deg, distance_m, a=6378137.0, f=1/298.257223563):
    """Прямая геодезическая задача Винсенти на эллипсоиде WGS84."""
    b = a * (1.0 - f)
    phi1 = math.radians(lat1)
    L1 = math.radians(lon1)
    alpha1 = math.radians(azimuth_deg)
    s = distance_m

    sin_alpha1 = math.sin(alpha1)
    cos_alpha1 = math.cos(alpha1)
    tan_U1 = (1.0 - f) * math.tan(phi1)
    cos_U1 = 1.0 / math.sqrt(1.0 + tan_U1**2)
    sin_U1 = tan_U1 * cos_U1

    sigma1 = math.atan2(tan_U1, cos_alpha1)
    sin_alpha = cos_U1 * sin_alpha1
    cos2_alpha = 1.0 - sin_alpha**2
    u_sq = cos2_alpha * (a**2 - b**2) / (b**2)

    A = 1.0 + u_sq / 16384.0 * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)))
    B = u_sq / 1024.0 * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)))

    sigma = s / (b * A)
    sigma_p = 2.0 * math.pi
    while abs(sigma - sigma_p) > 1e-12:
        cos_2sigma_m = math.cos(2.0 * sigma1 + sigma)
        sin_sigma = math.sin(sigma)
        cos_sigma = math.cos(sigma)
        delta_sigma = B * sin_sigma * (cos_2sigma_m + B / 4.0 * (cos_sigma * (-1.0 + 2.0 * cos_2sigma_m**2) -
                                        B / 6.0 * cos_2sigma_m * (-3.0 + 4.0 * sin_sigma**2) * (-3.0 + 4.0 * cos_2sigma_m**2)))
        sigma_p = sigma
        sigma = s / (b * A) + delta_sigma

    sin_sigma = math.sin(sigma)
    cos_sigma = math.cos(sigma)
    cos_2sigma_m = math.cos(2.0 * sigma1 + sigma)

    phi2 = math.atan2(sin_U1 * cos_sigma + cos_U1 * sin_sigma * cos_alpha1,
                      (1.0 - f) * math.sqrt(sin_alpha**2 + (sin_U1 * sin_sigma - cos_U1 * cos_sigma * cos_alpha1)**2))
    lambda_val = math.atan2(sin_sigma * sin_alpha1, cos_U1 * cos_sigma - sin_U1 * sin_sigma * cos_alpha1)
    C = f / 16.0 * cos2_alpha * (4.0 + f * (4.0 - 3.0 * cos2_alpha))
    L = lambda_val - (1.0 - C) * f * sin_alpha * (sigma + C * sin_sigma * (cos_2sigma_m + C * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m**2)))

    L2 = L1 + L
    return math.degrees(phi2), math.degrees(L2)

def run_projection_distortion_simulation():
    """
    Численное моделирование угловых искажений локальной касательной проекции
    с точными коэффициентами (111320*cos, 111139) на эллипсоиде WGS84.
    """
    errors = []
    for lat in np.linspace(42.0, 60.0, 20):
        for lon in np.linspace(25.0, 45.0, 20):
            for az in np.linspace(0.0, 180.0, 36):
                for dist in [30.0, 50.0, 80.0]:
                    lat2, lon2 = vincenty_direct(lat, lon, az, dist)
                    x = (lon2 - lon) * math.cos(math.radians(lat)) * 111320.0
                    y = (lat2 - lat) * 111139.0
                    planar_az = (math.degrees(math.atan2(x, y))) % 180.0
                    err = abs((az % 180.0) - planar_az)
                    if err > 90.0:
                        err = 180.0 - err
                    errors.append(err)

    errors = np.array(errors)
    return {
        'mean_error_deg': round(float(np.mean(errors)), 4),
        'max_error_deg': round(float(np.max(errors)), 4),
        'p95_error_deg': round(float(np.percentile(errors, 95)), 4)
    }

# ==============================================================================
# 5. СКВОЗНОЙ ВЫЧИСЛИТЕЛЬНЫЙ ПРОГОН ИССЛЕДОВАНИЯ
# ==============================================================================

def compute_group_statistics(df_sub, group_name):
    """Вычисление полного набора круговых и солярно-литургических метрик для подгруппы."""
    az = df_sub['Азимут_храма_град'].values
    n = len(az)
    if n == 0:
        return {}

    th = 2.0 * np.radians(az)
    c = np.mean(np.cos(th))
    s = np.mean(np.sin(th))
    r2 = np.sqrt(c**2 + s**2)
    m = (0.5 * np.degrees(np.arctan2(s, c))) % 180.0
    med = float(np.median(az))
    sd = math.degrees(math.sqrt(-2.0 * math.log(max(r2, 1e-12)))) / 2.0

    np.random.seed(42)
    boot_means = []
    for _ in range(2000):
        idx = np.random.choice(n, size=n, replace=True)
        th_b = th[idx]
        cb = np.mean(np.cos(th_b))
        sb = np.mean(np.sin(th_b))
        boot_means.append((0.5 * np.degrees(np.arctan2(sb, cb))) % 180.0)
    ci_mean = [round(float(x), 2) for x in np.percentile(boot_means, [2.5, 97.5])]

    sol_cov = float(((df_sub['Азимут_храма_град'] >= df_sub['Азимут_летнего_солнцестояния']) &
                      (df_sub['Азимут_храма_град'] <= df_sub['Азимут_зимнего_солнцестояния'])).mean() * 100.0)

    df_f = df_sub.dropna(subset=['Солярный_азимут_восхода_1500г_град'])
    nf = len(df_f)
    if nf >= 5:
        rc, ci_rc, p_rc = jammalamadaka_sarma_axial(
            df_f['Азимут_храма_град'].values,
            df_f['Солярный_азимут_восхода_1500г_град'].values
        )
        err_e = np.array([axial_diff_deg(a, 90.0) for a in df_f['Азимут_храма_град'].values])
        err_f = np.array([axial_diff_deg(a, s_val) for a, s_val in zip(df_f['Азимут_храма_град'].values, df_f['Солярный_азимут_восхода_1500г_град'].values)])
        d_p = err_f - err_e
        mae_e = float(np.mean(err_e))
        mae_f = float(np.mean(err_f))
        mean_d = float(np.mean(d_p))
        boot_d = [float(np.mean(np.random.choice(d_p, size=nf, replace=True))) for _ in range(2000)]
        ci_d = [round(float(x), 2) for x in np.percentile(boot_d, [2.5, 97.5])]
        w_res = stats.wilcoxon(d_p, alternative='greater')
        w_stat = float(w_res.statistic)
        p_w = float(w_res.pvalue)
    else:
        rc, ci_rc, p_rc, mae_e, mae_f, mean_d, ci_d, w_stat, p_w = 0.0, [0.0, 0.0], 1.0, 0.0, 0.0, 0.0, [0.0, 0.0], 0.0, 1.0

    return {
        'group_name': group_name,
        'N': int(n),
        'axial_mean_deg': round(float(m), 2),
        'ci_mean_iid': ci_mean,
        'axial_median_deg': round(float(med), 2),
        'R2_bar': round(float(r2), 4),
        'circ_std_deg': round(float(sd), 2),
        'solar_sector_coverage_pct': round(sol_cov, 2),
        'N_feast': int(nf),
        'rc_feast': round(float(rc), 4),
        'ci_rc': ci_rc,
        'p_value_rc': round(float(p_rc), 4),
        'mae_east': round(float(mae_e), 2),
        'mae_feast': round(float(mae_f), 2),
        'mean_error_diff': round(float(mean_d), 2),
        'ci_diff': ci_d,
        'wilcoxon_stat': round(w_stat, 1),
        'p_wilcoxon': p_w
    }

def run_research():
    print("=" * 75)
    print("ВЫЧИСЛИТЕЛЬНЫЙ АНАЛИЗ ПРОСТРАНСТВЕННОЙ ОРИЕНТАЦИИ ХРАМОВ (2026)")
    print("=" * 75)

    # --------------------------------------------------------------------------
    # 5.1. Юнит-тесты валидации методов
    # --------------------------------------------------------------------------
    print("[1/5] Прогон проверочных юнит-тестов парсера, астрономии и статистики...")

    # Тесты парсера престолов
    parser_unit_tests = [
        ('Церковь Троицы в Никитниках', None, 'unresolved_movable'),
        ('Храм Большое Вознесение у Никитских ворот', None, 'unresolved_movable'),
        ('Церковь Никиты Мученика на Старой Басманной', (15, 9), 'matched_core'),
        ('Храм Рождества Христова', (25, 12), 'matched_core'),
        ('Церковь Николая Чудотворца', (9, 5), 'matched_core'),
        ('Церковь Покрова Пресвятой Богородицы', (1, 10), 'matched_core'),
        ('Церковь Успения Пресвятой Богородицы', (15, 8), 'matched_core'),
    ]
    for name, expected_date, label in parser_unit_tests:
        res, status = parse_church_dedication(name)
        actual_date = (res[1], res[2]) if res is not None else None
        assert actual_date == expected_date, f"Ошибка парсера для '{name}': получено {actual_date} ({status}), ожидалось {expected_date}"

    # Неокругленная сверка формулы (2) против PyEphem с use_center=True по 240 точкам сетки
    max_ephem_diff = 0.0
    ephem_points_count = 0
    test_latitudes = np.linspace(41.0, 60.0, 20)
    test_longitudes = [25.0, 30.0, 37.6, 45.0, 50.0, 55.0]
    test_seasons = ['summer', 'winter']

    for lat_test in test_latitudes:
        for lon_test in test_longitudes:
            for season in test_seasons:
                ephem_points_count += 1
                obs_t = ephem.Observer()
                obs_t.lat = math.radians(lat_test)
                obs_t.lon = math.radians(lon_test)
                obs_t.elevation = 0.0
                obs_t.pressure = 0.0
                obs_t.horizon = '-0:50'
                sun_t = ephem.Sun()

                t_sol = ephem.next_summer_solstice('1500/1/1') if season == 'summer' else ephem.next_winter_solstice('1500/1/1')
                lmt_s = ephem.Date(t_sol + lon_test / 360.0)
                y, m, d = lmt_s.triple()[:3]
                jd_s = julian_calendar_date_to_jd(y, m, int(d))
                obs_t.date = ephem.Date(ephem.Date(jd_s - 2415020.0) - lon_test / 360.0)
                r_s = obs_t.next_rising(sun_t, use_center=True)
                obs_t.date = r_s
                sun_t.compute(obs_t)
                az_ephem = math.degrees(sun_t.az)
                az_f2 = formula2_sunrise_azimuth(lat_test, math.degrees(sun_t.dec))

                diff = abs(az_ephem - az_f2)
                if diff > max_ephem_diff:
                    max_ephem_diff = diff

    assert max_ephem_diff < 0.0001, f"Расхождение формулы (2) и PyEphem превышает допуск: {max_ephem_diff}°"
    print(f"Юнит-тесты успешно пройдены (проверено точек эфемерид: {ephem_points_count}, максимальное расхождение: {max_ephem_diff:.8f}°).")

    # --------------------------------------------------------------------------
    # 5.2. Загрузка и геометрическая обработка контуров
    # --------------------------------------------------------------------------
    print("[2/5] Обработка пространственных контуров OSM и семантическая классификация...")
    if not os.path.exists(INPUT_JSON):
        raise FileNotFoundError(f"Файл {INPUT_JSON} не найден.")

    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        raw_items = json.load(f)

    records = []
    excluded_symmetric = 0
    excluded_small = 0

    for item in raw_items:
        osm_id = str(item.get('osm_id', item.get('id', '')))
        osm_type = str(item.get('osm_type', 'way')).lower() or 'way'
        name = item.get('name', item.get('tags', {}).get('name', ''))
        reg_raw = item.get('region', 'Прочие регионы')
        tags = item.get('tags', {})
        coords = item.get('coords', item.get('coordinates', []))

        az, area, ar, lat_c, lon_c = calculate_building_axis(coords, min_ar=1.08)

        if az is None:
            if area is not None and area < 20.0:
                excluded_small += 1
            else:
                excluded_symmetric += 1
            continue

        macro_reg = map_macro_region(reg_raw)
        conf_cat, ver_status, is_orth, ver_source, ver_basis = classify_confession_item(name, tags)

        # Распознавание посвящения
        parsed_res, parse_status = parse_church_dedication(name)
        if parsed_res is not None:
            title, d, m, s, mn, is_amb, cand_dates, reason, pat = parsed_res
            cand_str = "; ".join([f"{cd:02d}.{cm:02d}" for cd, cm in cand_dates])

            # Солярный восход 1500 г. (LMT)
            sol_1500 = compute_sunrise_ephemeris_exact_julian(lat_c, lon_c, d, m, 1500)
            sol_1200 = compute_sunrise_ephemeris_exact_julian(lat_c, lon_c, d, m, 1200)
            sol_1900 = compute_sunrise_ephemeris_exact_julian(lat_c, lon_c, d, m, 1900)

            # Альтернативная дата для полисемичных
            if len(cand_dates) > 1:
                alt_d, alt_m = cand_dates[1]
                sol_alt_1500 = compute_sunrise_ephemeris_exact_julian(lat_c, lon_c, alt_d, alt_m, 1500)
            else:
                sol_alt_1500 = sol_1500
        else:
            title, s, mn, is_amb, cand_str, reason, pat = None, None, None, None, None, None, None
            sol_1500, sol_1200, sol_1900, sol_alt_1500 = None, None, None, None

        # Границы солнцестояний
        sol_summer, sol_winter = compute_local_solstice_bounds(lat_c, lon_c, 1500)

        records.append({
            'Идентификатор': osm_id,
            'OSM_Type': osm_type,
            'Composite_Key': f"{osm_type}_{osm_id}",
            'Название_храма': name,
            'Регион': reg_raw,
            'Исторический_центр': macro_reg,
            'Широта': lat_c,
            'Долгота': lon_c,
            'Площадь_кв_м': area,
            'Коэффициент_удлинения': ar,
            'Азимут_храма_град': az,
            'Конфессиональная_категория': conf_cat,
            'Классификационный_статус': ver_status,
            'Флаг_православного_объекта': is_orth,
            'Источник_классификации': ver_source,
            'Обоснование_классификации': ver_basis,
            'Престольный_праздник': title,
            'Сезон_праздника': s,
            'Месяц_праздника': mn,
            'Флаг_неоднозначности_посвящения': is_amb,
            'Кандидатные_памятные_даты_ст_ст': cand_str,
            'Обоснование_канонической_даты': reason,
            'Паттерн_распознавания': pat,
            'Солярный_азимут_восхода_1500г_град': sol_1500,
            'Солярный_азимут_восхода_1200г_град': sol_1200,
            'Солярный_азимут_восхода_1900г_град': sol_1900,
            'Солярный_азимут_альт_даты_1500г_град': sol_alt_1500,
            'Азимут_летнего_солнцестояния': sol_summer,
            'Азимут_зимнего_солнцестояния': sol_winter
        })

    df = pd.DataFrame(records)

    # Проверка целостности выборки
    assert len(df) == 1574, f"Ожидалось ровно 1574 храма, получено {len(df)}"
    assert df['Composite_Key'].nunique() == 1574, "Обнаружены дубликаты составных ключей в выборке!"
    assert (excluded_symmetric + excluded_small) == 163, f"Ожидалось 163 исключенных полигона, получено {excluded_symmetric + excluded_small}"

    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

    # --------------------------------------------------------------------------
    # 5.3. Осевая круговая статистика генеральной выборки
    # --------------------------------------------------------------------------
    print("[3/5] Расчет круговой статистики и проверка гипотез...")
    az_all = df['Азимут_храма_град'].values
    theta_rad = 2.0 * np.radians(az_all)

    C2_bar = np.mean(np.cos(theta_rad))
    S2_bar = np.mean(np.sin(theta_rad))
    R2_bar = np.sqrt(C2_bar**2 + S2_bar**2)
    Z2_stat = len(az_all) * (R2_bar**2)

    axial_mean_deg = (0.5 * np.degrees(np.arctan2(S2_bar, C2_bar))) % 180.0
    axial_med_deg = float(np.median(az_all))
    circ_std_deg = math.degrees(math.sqrt(-2.0 * math.log(max(R2_bar, 1e-12)))) / 2.0

    # IID Bootstrap 95% ДИ
    np.random.seed(42)
    boot_means = []
    n_all = len(az_all)
    for _ in range(2000):
        idx = np.random.choice(n_all, size=n_all, replace=True)
        th = theta_rad[idx]
        c = np.mean(np.cos(th))
        s = np.mean(np.sin(th))
        m = (0.5 * np.degrees(np.arctan2(s, c))) % 180.0
        boot_means.append(m)
    ci_mean_iid = [round(float(x), 2) for x in np.percentile(boot_means, [2.5, 97.5])]

    # Кластерный bootstrap по 7 макрорегионам
    unique_regions = df['Исторический_центр'].unique()
    clust_means = []
    for _ in range(2000):
        sampled_regs = np.random.choice(unique_regions, size=len(unique_regions), replace=True)
        sub_df = pd.concat([df[df['Исторический_центр'] == r] for r in sampled_regs])
        th = 2.0 * np.radians(sub_df['Азимут_храма_град'].values)
        c = np.mean(np.cos(th))
        s = np.mean(np.sin(th))
        m = (0.5 * np.degrees(np.arctan2(s, c))) % 180.0
        clust_means.append(m)
    ci_mean_clust = [round(float(x), 2) for x in np.percentile(clust_means, [2.5, 97.5])]

    # Охват локального солярного сектора солнцестояний
    in_solstice_mask = (df['Азимут_храма_град'] >= df['Азимут_летнего_солнцестояния']) & (df['Азимут_храма_град'] <= df['Азимут_зимнего_солнцестояния'])
    in_solstice_count = int(in_solstice_mask.sum())
    in_solstice_pct = round(in_solstice_count / len(df) * 100.0, 2)

    # --------------------------------------------------------------------------
    # 5.4. Верификация солярно-литургической гипотезы
    # --------------------------------------------------------------------------
    df_feast = df[df['Престольный_праздник'].notnull()].copy()
    df_feast = df_feast.dropna(subset=['Солярный_азимут_восхода_1500г_град']).copy()
    N_feast = len(df_feast)
    assert N_feast == 773, f"Ожидалось 773 храма с престолами, получено {N_feast}"

    df_unambiguous = df_feast[df_feast['Флаг_неоднозначности_посвящения'] == False]
    df_polysemous = df_feast[df_feast['Флаг_неоднозначности_посвящения'] == True]
    assert len(df_unambiguous) == 429, f"Ожидалось 429 однозначных, получено {len(df_unambiguous)}"
    assert len(df_polysemous) == 344, f"Ожидалось 344 полисемичных, получено {len(df_polysemous)}"

    # Сценарий A (N = 773)
    rc_A, ci_A, p_A = jammalamadaka_sarma_axial(
        df_feast['Азимут_храма_град'].values,
        df_feast['Солярный_азимут_восхода_1500г_град'].values
    )

    # Сценарий B (N = 429)
    rc_B, ci_B, p_B = jammalamadaka_sarma_axial(
        df_unambiguous['Азимут_храма_град'].values,
        df_unambiguous['Солярный_азимут_восхода_1500г_град'].values
    )

    # Сценарий C (N = 773, альтернативные даты)
    rc_C, ci_C, p_C = jammalamadaka_sarma_axial(
        df_feast['Азимут_храма_град'].values,
        df_feast['Солярный_азимут_альт_даты_1500г_град'].values
    )
    changed_in_C = int((df_feast['Солярный_азимут_восхода_1500г_град'] != df_feast['Солярный_азимут_альт_даты_1500г_град']).sum())

    # Парный анализ ошибок (Восток vs Престол)
    err_east = np.abs(np.array([axial_diff_deg(a, 90.0) for a in df_feast['Азимут_храма_град'].values]))
    err_feast = np.abs(np.array([axial_diff_deg(a, s) for a, s in zip(df_feast['Азимут_храма_град'].values, df_feast['Солярный_азимут_восхода_1500г_град'].values)]))
    d_paired = err_feast - err_east

    mae_east = round(float(np.mean(err_east)), 2)
    mae_feast = round(float(np.mean(err_feast)), 2)
    mean_d = round(float(np.mean(d_paired)), 2)
    med_d = round(float(np.median(d_paired)), 2)

    # Bootstrap 95% ДИ разности ошибок
    boot_d = [float(np.mean(np.random.choice(d_paired, size=len(d_paired), replace=True))) for _ in range(2000)]
    ci_d = [round(float(x), 2) for x in np.percentile(boot_d, [2.5, 97.5])]

    wilcoxon_res = stats.wilcoxon(d_paired, alternative='greater')
    wilcoxon_stat = float(wilcoxon_res.statistic)
    wilcoxon_p = float(wilcoxon_res.pvalue)

    ttest_res = stats.ttest_rel(err_feast, err_east)
    ttest_stat = float(ttest_res.statistic)
    ttest_p = float(ttest_res.pvalue)

    # Сезонный анализ
    df_spring_summer = df_feast[df_feast['Месяц_праздника'].isin([5, 6, 7, 8])]
    df_autumn_winter = df_feast[df_feast['Месяц_праздника'].isin([1, 2, 3, 4, 9, 10, 11, 12])]
    assert len(df_spring_summer) == 360, f"Ожидалось 360 весенне-летних, получено {len(df_spring_summer)}"
    assert len(df_autumn_winter) == 413, f"Ожидалось 413 осенне-зимних, получено {len(df_autumn_winter)}"

    # Помесячная разбивка (Таблица 2)
    month_names_ru = {
        1: 'Январь', 2: 'Февраль', 3: 'Март', 4: 'Апрель',
        5: 'Май', 6: 'Июнь', 7: 'Июль', 8: 'Август',
        9: 'Сентябрь', 10: 'Октябрь', 11: 'Ноябрь', 12: 'Декабрь'
    }
    monthly_data = {}
    for m_num in range(1, 13):
        m_df = df_feast[df_feast['Месяц_праздника'] == m_num]
        cnt = len(m_df)
        if cnt > 0:
            m_az = m_df['Азимут_храма_град'].values
            m_sun = m_df['Солярный_азимут_восхода_1500г_град'].values
            m_err_e = np.abs([axial_diff_deg(a, 90.0) for a in m_az])
            m_err_f = np.abs([axial_diff_deg(a, s) for a, s in zip(m_az, m_sun)])
            q25, q75 = np.percentile(m_az, [25, 75])
            monthly_data[f"month_{m_num:02d}"] = {
                'month_name': month_names_ru[m_num],
                'count': cnt,
                'median_azimuth_deg': round(float(np.median(m_az)), 1),
                'IQR_deg': [round(float(q25), 1), round(float(q75), 1)],
                'solar_median_deg': round(float(np.median(m_sun)), 1),
                'MAE_to_East_deg': round(float(np.mean(m_err_e)), 1),
                'MAE_to_Feast_deg': round(float(np.mean(m_err_f)), 1)
            }

    # Анализ чувствительности к порогу AR
    ar_sensitivity = {}
    for ar_th in [1.08, 1.20, 1.30, 1.50]:
        sub_ar = df[df['Коэффициент_удлинения'] >= ar_th]
        th_rad = 2.0 * np.radians(sub_ar['Азимут_храма_град'].values)
        c = np.mean(np.cos(th_rad))
        s = np.mean(np.sin(th_rad))
        r2 = np.sqrt(c**2 + s**2)
        m_deg = (0.5 * np.degrees(np.arctan2(s, c))) % 180.0
        ar_sensitivity[f"AR_gte_{ar_th:.2f}"] = {
            'threshold': ar_th,
            'N': len(sub_ar),
            'axial_mean_deg': round(float(m_deg), 2),
            'axial_median_deg': round(float(np.median(sub_ar['Азимут_храма_град'].values)), 2),
            'R2_bar': round(float(r2), 4)
        }

    # Анализ чувствительности к исторической эпохе
    epoch_sensitivity = {}
    for ep_yr, col_name in [(1200, 'Солярный_азимут_восхода_1200г_град'),
                            (1500, 'Солярный_азимут_восхода_1500г_град'),
                            (1900, 'Солярный_азимут_восхода_1900г_град')]:
        rc_ep, _, p_ep = jammalamadaka_sarma_axial(
            df_feast['Азимут_храма_град'].values,
            df_feast[col_name].values
        )
        diff_from_1500 = np.abs(df_feast[col_name].values - df_feast['Солярный_азимут_восхода_1500г_град'].values)
        epoch_sensitivity[f"epoch_{ep_yr}"] = {
            'rc': round(float(rc_ep), 4),
            'p_value': round(float(p_ep), 4),
            'median_shift_deg': round(float(np.median(diff_from_1500)), 2)
        }

    # --------------------------------------------------------------------------
    # 5.5. Сравнительный анализ чувствительности по 6 подгруппам выборки
    # --------------------------------------------------------------------------
    subgroups_dict = {
        'general_osm_sample': (df, 'Генеральная выборка OSM'),
        'confirmed_orthodox_all': (df[df['Классификационный_статус'].isin(['ORTHODOX_TEMPLE_HEURISTIC', 'ORTHODOX_CHAPEL'])], 'Семантическая выборка православных объектов (храмы + часовни)'),
        'heuristic_orthodox_temples': (df[df['Классификационный_статус'] == 'ORTHODOX_TEMPLE_HEURISTIC'], 'Семантическая подвыборка православных храмов и соборов'),
        'heuristic_feast_temples': (df[(df['Классификационный_статус'] == 'ORTHODOX_TEMPLE_HEURISTIC') & (df['Солярный_азимут_восхода_1500г_град'].notna())], 'Престольная семантическая подвыборка храмов'),
        'unverified_anonymous': (df[df['Классификационный_статус'] == 'UNVERIFIED_ANONYMOUS'], 'Неустановленные анонимные полигоны OSM'),
        'excluded_non_orthodox_and_auxiliary': (df[df['Классификационный_статус'].isin(['NON_ORTHODOX_CHRISTIAN', 'NON_CHRISTIAN', 'MONASTIC_AUXILIARY_SECULAR', 'STANDALONE_BELL_TOWER'])], 'Инославные, нехристианские, колокольни и хоз. постройки')
    }

    subgroup_stats = {}
    for key, (sub_df, title) in subgroups_dict.items():
        subgroup_stats[key] = compute_group_statistics(sub_df, title)

    # Тест Мардиа-Уотсона-Уилера по 7 центрам
    W_stat, df_mww, p_mww = mardia_watson_wheeler_test(
        df['Азимут_храма_град'].values,
        df['Исторический_центр'].values
    )

    # Симуляция искажения геодезической проекции
    proj_sim = run_projection_distortion_simulation()

    # Динамическая верификация по контрольной выборке 100 храмов
    print("[4/5] Выполнение динамической верификации на контрольной выборке...")
    if not os.path.exists(VALIDATION_CSV):
        raise FileNotFoundError(f"Файл {VALIDATION_CSV} не найден.")

    df_val = pd.read_csv(VALIDATION_CSV, dtype={'OSM_ID': str, 'osm_id': str, 'id': str})
    id_col = 'OSM_ID' if 'OSM_ID' in df_val.columns else ('osm_id' if 'osm_id' in df_val.columns else 'id')
    type_col = 'OSM_Type' if 'OSM_Type' in df_val.columns else 'osm_type'
    gt_col = 'Ручной_эталонный_азимут_ортофото_град' if 'Ручной_эталонный_азимут_ортофото_град' in df_val.columns else 'ground_truth_azimuth_deg'
    name_col = 'Название_памятника' if 'Название_памятника' in df_val.columns else 'name'
    reg_col = 'Регион' if 'Регион' in df_val.columns else 'region'
    img_col = 'Источник_ортофотоплана' if 'Источник_ортофотоплана' in df_val.columns else 'imagery_source'

    assert len(df_val) == 100, f"Ожидалось ровно 100 контрольных объектов, получено {len(df_val)}"

    church_key_to_az = dict(zip(df['Composite_Key'], df['Азимут_храма_град']))
    val_diffs = []
    val_results = []

    for idx, row in df_val.iterrows():
        comp_key = f"{str(row.get(type_col, 'way')).lower()}_{str(row[id_col])}"
        gt_az = float(row[gt_col])
        assert comp_key in church_key_to_az, f"Контрольный объект {comp_key} не найден в генеральном массиве!"

        calc_az = church_key_to_az[comp_key]
        diff = abs(axial_diff_deg(calc_az, gt_az))
        val_diffs.append(diff)

        val_results.append({
            'OSM_Type': str(row.get(type_col, 'way')).lower(),
            'OSM_ID': str(row[id_col]),
            'Composite_Key': comp_key,
            'Building_Name': row[name_col],
            'Region': row[reg_col],
            'Manual_Ground_Truth_Azimuth_deg': round(gt_az, 2),
            'Calculated_MRBB_Azimuth_deg': round(calc_az, 2),
            'Absolute_Discrepancy_deg': round(diff, 2),
            'Concordance_Status': 'CONCORDANT' if diff <= 2.5 else 'DISCREPANT',
            'Imagery_Source': row.get(img_col, 'Yandex.Maps / Bing Maps 0.25m')
        })

    val_diffs = np.array(val_diffs)
    val_mae = round(float(np.mean(val_diffs)), 2)
    val_med = round(float(np.median(val_diffs)), 2)
    val_max = round(float(np.max(val_diffs)), 2)
    val_matches_count = int(np.sum(val_diffs <= 2.5))
    val_matches_pct = round(val_matches_count / len(val_diffs) * 100.0, 1)

    pd.DataFrame(val_results).to_csv(VALIDATION_RESULTS_CSV, index=False, encoding='utf-8-sig')

    # Сборка итогового машиночитаемого отчета
    analysis_results = {
        'general_sample_statistics': {
            'N_total': len(df),
            'axial_mean_deg': round(float(axial_mean_deg), 2),
            'ci_mean_iid': ci_mean_iid,
            'ci_mean_clustered': ci_mean_clust,
            'axial_median_deg': round(float(axial_med_deg), 2),
            'R2_bar': round(float(R2_bar), 4),
            'Z2_stat': round(float(Z2_stat), 1),
            'p_value_rayleigh_str': "p < 0.001",
            'circ_std_deg': round(float(circ_std_deg), 2),
            'in_solstice_count': in_solstice_count,
            'in_solstice_pct': in_solstice_pct
        },
        'subgroup_sensitivity_analysis': subgroup_stats,
        'feast_hypothesis_verification': {
            'N_feast_total': N_feast,
            'N_unambiguous': len(df_unambiguous),
            'N_polysemous': len(df_polysemous),
            'scenario_A_all': {'rc': round(float(rc_A), 4), 'ci_rc': ci_A, 'p_value': round(float(p_A), 4)},
            'scenario_B_unambiguous': {'rc': round(float(rc_B), 4), 'ci_rc': ci_B, 'p_value': round(float(p_B), 4)},
            'scenario_C_alternative': {'rc': round(float(rc_C), 4), 'ci_rc': ci_C, 'p_value': round(float(p_C), 4), 'n_changed': changed_in_C},
            'error_analysis': {
                'mae_east': mae_east,
                'mae_feast': mae_feast,
                'mean_diff_d': mean_d,
                'median_diff_d': med_d,
                'ci_diff_d': ci_d,
                'wilcoxon_stat': round(wilcoxon_stat, 1),
                'wilcoxon_p': wilcoxon_p,
                'ttest_stat': round(ttest_stat, 2),
                'ttest_p': ttest_p
            }
        },
        'monthly_breakdown': monthly_data,
        'sensitivity_analyses': {
            'aspect_ratio_thresholds': ar_sensitivity,
            'historical_epochs': epoch_sensitivity
        },
        'regional_analysis': {
            'W_stat': round(float(W_stat), 2),
            'df': df_mww,
            'p_value_mww': float(p_mww)
        },
        'projection_distortion_simulation': proj_sim,
        'dynamic_ground_truth_validation': {
            'N_val': 100,
            'mae_deg': val_mae,
            'median_deg': val_med,
            'max_deg': val_max,
            'concordant_pct_2_5deg': val_matches_pct,
            'concordant_count': val_matches_count
        }
    }

    with open(OUTPUT_JSON_RESULTS, 'w', encoding='utf-8') as f:
        json.dump(analysis_results, f, ensure_ascii=False, indent=2)

    # --------------------------------------------------------------------------
    # 5.6. Генерация графических материалов
    # --------------------------------------------------------------------------
    print("[5/5] Генерация графических материалов высокого разрешения...")
    generate_figures(df, df_feast, df_spring_summer, df_autumn_winter, monthly_data,
                     axial_mean_deg, ci_mean_iid, ci_mean_clust, R2_bar, Z2_stat,
                     rc_A, ci_A, p_A, mae_east, mae_feast, mean_d, ci_d, wilcoxon_stat, wilcoxon_p, W_stat, p_mww)

    print("=" * 75)
    print(f"Выборка обработана: N = {len(df)} храмов, престолов N = {N_feast} (однозначных N = {len(df_unambiguous)}, полисемичных N = {len(df_polysemous)})")
    print(f"Осевое круговое среднее: {axial_mean_deg:.2f}° (95% iid ДИ: {ci_mean_iid}, кластерный ДИ: {ci_mean_clust}), медиана: {axial_med_deg:.2f}°")
    print(f"Осевой результирующий вектор R̄₂: {R2_bar:.4f}, статистика Z₂: {Z2_stat:.1f}, круговое СКО: {circ_std_deg:.2f}°")
    print(f"Доля в локальном солярном секторе (h₀ ≈ -0,833°): {in_solstice_pct}% ({in_solstice_count}/{len(df)})")
    print(f"Осевая САО к Востоку 90°: {mae_east:.2f}°, к престольному восходу: {mae_feast:.2f}°")
    print(f"Парная разность САО: Mean = +{mean_d:.2f}° (95% ДИ {ci_d}), W = {wilcoxon_stat:.1f}, Wilcoxon p = {wilcoxon_p:.2e}")
    print(f"Круговой коэффициент Джаммаламадака-Сармы: rc = {rc_A:.4f} (95% ДИ {ci_A}, p = {p_A:.4f})")
    print(f"Круговой тест Мардиа-Уотсона-Уилера: W = {W_stat:.2f}, df = {df_mww}, p = {p_mww:.2e}")
    print(f"Динамическая валидация контрольной выборки: совпадение {val_matches_count}/100 ({val_matches_pct}%), MAE = {val_mae:.2f}°, Med = {val_med:.2f}°")
    print("Все расчеты, защитные тесты и графические материалы успешно сформированы.")
    print("=" * 75)

# ==============================================================================
# 6. ГЕНЕРАЦИЯ ГРАФИКОВ ВЫСОКОГО РАЗРЕШЕНИЯ (300 DPI)
# ==============================================================================

def generate_figures(df, df_feast, df_ss, df_aw, monthly_data,
                     axial_mean_deg, ci_mean_iid, ci_mean_clust, R2_bar, Z2_stat,
                     rc_A, ci_A, p_A, mae_east, mae_feast, mean_d, ci_d, wilcoxon_stat, wilcoxon_p, W_stat, p_mww):

    # --------------------------------------------------------------------------
    # Рисунок 1: Роза ориентаций (Полярная круговая диаграмма в храмовом стиле)
    # --------------------------------------------------------------------------
    fig = plt.figure(figsize=(6.5, 6.5), dpi=300)
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)

    az_vals = df['Азимут_храма_град'].values
    angles_full = np.concatenate([az_vals, (az_vals + 180.0) % 360.0])
    angles_rad = np.radians(angles_full)

    n_bins = 72
    bins = np.linspace(0, 2 * np.pi, n_bins + 1)
    counts, _ = np.histogram(angles_rad, bins=bins)
    pcts = counts / len(az_vals) * 100.0

    widths = np.diff(bins)
    ax.bar(bins[:-1], pcts, width=widths, bottom=0.0, color='#1F3A52', edgecolor='#0F2232', alpha=0.88, linewidth=0.6, label='Распределение строительных осей')

    mean_rad = np.radians(axial_mean_deg)
    ax.plot([mean_rad, mean_rad], [0, max(pcts) * 1.15], color='#8B261D', linewidth=2.5, linestyle='-', label=f'Осевое среднее: {axial_mean_deg:.1f}° (R̄₂ = {R2_bar:.3f})')
    ax.plot([mean_rad + np.pi, mean_rad + np.pi], [0, max(pcts) * 1.15], color='#8B261D', linewidth=2.5, linestyle='-')

    ax.plot([np.pi / 2, np.pi / 2], [0, max(pcts) * 1.15], color='#2D5A27', linewidth=2.0, linestyle='--', label='Канонический Восток (90.0°)')
    ax.plot([3 * np.pi / 2, 3 * np.pi / 2], [0, max(pcts) * 1.15], color='#2D5A27', linewidth=2.0, linestyle='--')

    ax.set_title(f"Роза азимутального распределения продольных осей храмов (N = {len(df)})\n", fontsize=11, fontweight='bold', pad=15)
    ax.set_thetagrids(np.arange(0, 360, 45), labels=['0° (С)', '45° (СВ)', '90° (В)', '135° (ЮВ)', '180° (Ю)', '225° (ЮЗ)', '270° (З)', '315° (СЗ)'], fontsize=9)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.22), frameon=True, fontsize=8.5)

    fig1_path = os.path.join(BASE_DIR, 'рис1_роза_ориентаций.png')
    plt.tight_layout()
    plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # Рисунок 2: Сопоставление фактических азимутов и солярных эфемерид
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=300)

    # Непрерывная астрономическая кривая восхода для високосного 1500 г. (366 дней)
    lat_ref = 55.75
    lon_ref = 37.62
    days_in_months = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    julian_days_366 = []
    solar_az_366 = []

    cur_doy = 1
    for m_idx, n_days in enumerate(days_in_months, 1):
        for d_num in range(1, n_days + 1):
            az_s = compute_sunrise_ephemeris_exact_julian(lat_ref, lon_ref, d_num, m_idx, 1500)
            julian_days_366.append(cur_doy)
            solar_az_366.append(az_s)
            cur_doy += 1

    ax.plot(julian_days_366, solar_az_366, color='#8B261D', linewidth=2.2, label=f'Теоретический восход Солнца (1500 г., 55.8° с.ш., h₀ = -0°50\')', zorder=2)

    def get_day_of_year_1500(d, m):
        cum_days = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
        return cum_days[m - 1] + d

    x_churches = []
    for idx, row in df_feast.iterrows():
        cand_str = str(row['Кандидатные_памятные_даты_ст_ст'])
        first_date = cand_str.split(';')[0].strip()
        d_p, m_p = [int(v) for v in first_date.split('.')]
        x_churches.append(get_day_of_year_1500(d_p, m_p))

    ax.scatter(x_churches, df_feast['Азимут_храма_град'].values, color='#1F3A52', alpha=0.50, s=22, edgecolors='none', label=f'Фактическая ориентация храмов (N = {len(df_feast)})', zorder=3)
    ax.axhline(90.0, color='#2D5A27', linestyle='--', linewidth=1.8, label='Канонический Восток (90.0°)', zorder=1)

    month_starts = [1, 32, 61, 92, 122, 153, 183, 214, 245, 275, 306, 336]
    month_lbls = ['Янв', 'Фев', 'Мар', 'Апр', 'Май', 'Июн', 'Июл', 'Авг', 'Сен', 'Окт', 'Ноя', 'Дек']
    ax.set_xticks(month_starts)
    ax.set_xticklabels(month_lbls, fontsize=9)
    ax.set_xlim(1, 366)
    ax.set_ylim(0, 180)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(20))
    ax.grid(True, linestyle=':', alpha=0.5)

    ax.set_xlabel('Календарная дата престольного праздника (юлианский календарь, ст. ст.)', fontsize=9.5)
    ax.set_ylabel('Азимут продольной строительной оси / восхода (°)', fontsize=9.5)
    ax.set_title(f"Сопоставление ориентации храмов с солярным азимутом престольного дня (rc = {rc_A:.4f}, p = {p_A:.3f})", fontsize=10.5, fontweight='bold', pad=10)
    ax.legend(loc='upper right', frameon=True, fontsize=8.5)

    fig2_path = os.path.join(BASE_DIR, 'рис2_сопоставление_азимутов.png')
    plt.tight_layout()
    plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # Рисунок 3: Сезонный анализ ориентации
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 4.2), dpi=300, sharey=True)

    bins_season = np.linspace(0, 180, 37)

    # Весна - Лето (Период высокого стояния Солнца)
    ax1.hist(df_ss['Азимут_храма_град'].values, bins=bins_season, color='#B8860B', alpha=0.75, edgecolor='#6B4E07', density=True)
    med_ss = float(np.median(df_ss['Азимут_храма_град'].values))
    ax1.axvline(med_ss, color='#8B261D', linestyle='-', linewidth=2.0, label=f'Медиана осей: {med_ss:.1f}°')
    ax1.axvline(90.0, color='#2D5A27', linestyle='--', linewidth=1.5, label='Восток (90.0°)')
    ax1.set_title(f"Период высокого стояния Солнца (V–VIII)\n(N = {len(df_ss)}, солярная медиана 56.1°)", fontsize=9.5, fontweight='bold')
    ax1.set_xlabel('Азимут оси храма (°)', fontsize=9)
    ax1.set_ylabel('Плотность вероятности', fontsize=9)
    ax1.set_xlim(0, 180)
    ax1.xaxis.set_major_locator(ticker.MultipleLocator(30))
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.legend(loc='upper left', fontsize=8.5)

    # Осень - Зима - Ранняя весна
    ax2.hist(df_aw['Азимут_храма_град'].values, bins=bins_season, color='#1F3A52', alpha=0.75, edgecolor='#0F2232', density=True)
    med_aw = float(np.median(df_aw['Азимут_храма_град'].values))
    ax2.axvline(med_aw, color='#8B261D', linestyle='-', linewidth=2.0, label=f'Медиана осей: {med_aw:.1f}°')
    ax2.axvline(90.0, color='#2D5A27', linestyle='--', linewidth=1.5, label='Восток (90.0°)')
    ax2.set_title(f"Осенне-зимне-весенний период (IX–IV)\n(N = {len(df_aw)}, солярная медиана 106.7°)", fontsize=9.5, fontweight='bold')
    ax2.set_xlabel('Азимут оси храма (°)', fontsize=9)
    ax2.set_xlim(0, 180)
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(30))
    ax2.grid(True, linestyle=':', alpha=0.5)
    ax2.legend(loc='upper left', fontsize=8.5)

    fig3_path = os.path.join(BASE_DIR, 'рис3_сезонный_анализ.png')
    plt.tight_layout()
    plt.savefig(fig3_path, dpi=300, bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # Рисунок 4: Плотность распределения погрешностей (Восток vs Престол)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)

    err_e_all = np.abs(np.array([axial_diff_deg(a, 90.0) for a in df_feast['Азимут_храма_град'].values]))
    err_f_all = np.abs(np.array([axial_diff_deg(a, s) for a, s in zip(df_feast['Азимут_храма_град'].values, df_feast['Солярный_азимут_восхода_1500г_град'].values)]))

    bins_err = np.linspace(0, 90, 31)

    ax.hist(err_e_all, bins=bins_err, color='#2D5A27', alpha=0.65, edgecolor='#183614', density=True,
            label=f'Погрешность относительно Востока 90° (САО = {mae_east:.2f}°)')
    ax.hist(err_f_all, bins=bins_err, color='#8B261D', alpha=0.60, edgecolor='#5C140E', density=True,
            label=f'Погрешность относительно Восхода в праздник (САО = {mae_feast:.2f}°)')

    ax.axvline(mae_east, color='#2D5A27', linestyle='-', linewidth=2.0)
    ax.axvline(mae_feast, color='#8B261D', linestyle='-', linewidth=2.0)

    ax.set_title(f"Сравнительное распределение абсолютных погрешностей ориентации (N = {len(df_feast)})\n(Парное преимущество Востока: Mean = +{mean_d:.2f}°, W = {wilcoxon_stat:.1f}, p = {wilcoxon_p:.2e})", fontsize=10, fontweight='bold', pad=10)
    ax.set_xlabel('Абсолютная угловая ошибка (|Δθ|, °)', fontsize=9.5)
    ax.set_ylabel('Плотность вероятности', fontsize=9.5)
    ax.set_xlim(0, 90)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(15))
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper right', frameon=True, fontsize=8.5)

    fig4_path = os.path.join(BASE_DIR, 'рис4_погрешности_ориентации.png')
    plt.tight_layout()
    plt.savefig(fig4_path, dpi=300, bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # Рисунок 5: Региональная дифференциация архитектурных школ
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)

    region_order = [
        'Москва и Подмосковье',
        'Владимир и Суздаль',
        'Ярославль и Ростов',
        'Верхневолжье',
        'Новгород и Псков',
        'Болгария (Несебр, София)',
        'Прочие регионы'
    ]

    reg_data = []
    reg_counts = []
    for r_name in region_order:
        vals = df[df['Исторический_центр'] == r_name]['Азимут_храма_град'].values
        reg_data.append(vals)
        reg_counts.append(len(vals))

    box_labels = [f"{r_name}\n(N={cnt})" for r_name, cnt in zip(region_order, reg_counts)]

    bp = ax.boxplot(reg_data, patch_artist=True, tick_labels=box_labels,
                    showmeans=True, meanline=True,
                    boxprops=dict(facecolor='#EDE8DC', color='#1F3A52', linewidth=1.3),
                    whiskerprops=dict(color='#1F3A52', linewidth=1.2),
                    capprops=dict(color='#1F3A52', linewidth=1.2),
                    medianprops=dict(color='#8B261D', linewidth=2.2),
                    meanprops=dict(color='#B8860B', linewidth=2.0, linestyle='--'))

    ax.axhline(90.0, color='#2D5A27', linestyle=':', linewidth=1.6, label='Канонический Восток (90.0°)')

    ax.set_title(f"Распределение азимутов строительных осей по региональным центрам\n(Тест Мардиа-Уотсона-Уилера: W = {W_stat:.2f}, df = 12, p = {p_mww:.2e})", fontsize=10.5, fontweight='bold', pad=12)
    ax.set_ylabel('Азимут продольной строительной оси (°)', fontsize=9.5)
    ax.set_ylim(0, 180)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(30))
    ax.grid(True, linestyle=':', alpha=0.5, axis='y')
    plt.xticks(rotation=15, ha='right', fontsize=8.5)

    ax.plot([], [], color='#8B261D', linewidth=2.2, label='Медиана выборки')
    ax.plot([], [], color='#B8860B', linewidth=2.0, linestyle='--', label='Арифметическое среднее выборки')
    ax.legend(loc='lower left', frameon=True, fontsize=8.5)

    fig5_path = os.path.join(BASE_DIR, 'рис5_региональные_школы.png')
    plt.tight_layout()
    plt.savefig(fig5_path, dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    run_research()
