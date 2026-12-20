#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Модуль пространственной выборки, семантической классификации и аудита OpenStreetMap.
Исследование: Пространственная ориентация православных храмов (2026).

Модуль выполняет:
  1. Пообъектный аудит и семантическую классификацию всех N = 1737 кандидатов OSM:
     - Разделение на 7 взаимоисключающих категорий:
       1) ORTHODOX_TEMPLE_HEURISTIC — семантически выделенные православные храмы и соборы;
       2) ORTHODOX_CHAPEL — православные часовни;
       3) UNVERIFIED_ANONYMOUS — анонимные полигоны OSM без наименования и тегов конфессии;
       4) NON_ORTHODOX_CHRISTIAN — католические, протестантские, баптистские, лютеранские, армянские храмы;
       5) NON_CHRISTIAN — иудаизм (синагоги), ислам (мечети);
       6) MONASTIC_AUXILIARY_SECULAR — гражданские, келейные и хозяйственные корпуса;
       7) STANDALONE_BELL_TOWER — отдельно стоящие колокольни и звонницы без алтарного объема.
  2. Геометрическую фильтрацию по порогу вытянутости Aspect Ratio >= 1.08 и площади Area >= 20.0 кв.м:
     - 163 исключено (17 из-за малой площади < 20 кв.м, 146 из-за центрической/симметричной формы AR < 1.08);
     - 1574 включено в генеральную исследовательскую выборку.
  3. Формирование пообъектного журнала osm_filtering_audit_itemized.csv и сводки osm_filtering_audit_table.csv.
"""

import os
import re
import json
import math
import pandas as pd
import numpy as np
from shapely.geometry import Polygon

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_JSON = os.path.join(BASE_DIR, 'unified_churches_macro.json')
OUTPUT_AUDIT_CSV = os.path.join(BASE_DIR, 'osm_filtering_audit_table.csv')
OUTPUT_ITEMIZED_AUDIT_CSV = os.path.join(BASE_DIR, 'osm_filtering_audit_itemized.csv')

def calculate_polygon_axis_and_filter(coords, min_ar=1.08):
    """
    Расчет продольной строительной оси методом Minimum Rotated Bounding Box (MRBB)
    в локальной касательной метрической проекции с центром в среднем арифметическом координат вершин.
    """
    if not coords or len(coords) < 3:
        return None, 0.0, 1.0, 0.0, 0.0, 'EXCLUDED_SMALL_FOOTPRINT', 'Недостаточно точек полигона (< 3)'

    lats = [c[0] for c in coords]
    lons = [c[1] for c in coords]
    lat_mean = float(np.mean(lats))
    lon_mean = float(np.mean(lons))

    x = [(lon - lon_mean) * np.cos(np.radians(lat_mean)) * 111320.0 for lon in lons]
    y = [(lat - lat_mean) * 111139.0 for lat in lats]

    poly = Polygon(list(zip(x, y)))
    if not poly.is_valid or poly.area < 20.0:
        area_val = poly.area if poly.is_valid else 0.0
        return None, area_val, 1.0, lat_mean, lon_mean, 'EXCLUDED_SMALL_FOOTPRINT', f'Площадь полигона ({area_val:.1f} кв.м) меньше порога 20.0 кв.м'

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
        return None, poly.area, aspect_ratio, lat_mean, lon_mean, 'EXCLUDED_SYMMETRIC_ASPECT_RATIO', f'Коэффициент удлинения ({aspect_ratio:.3f}) меньше порога {min_ar} (центрический/симметричный объем)'

    angle_rad = math.atan2(long_dy, long_dx)
    azimuth = (90.0 - math.degrees(angle_rad)) % 360.0

    if azimuth > 180.0:
        azimuth = (azimuth + 180.0) % 360.0
    if azimuth > 180.0:
        azimuth -= 180.0

    return azimuth, poly.area, aspect_ratio, lat_mean, lon_mean, 'INCLUDED_IN_SAMPLE', f'Продольная ось устойчива (AR = {aspect_ratio:.2f} >= {min_ar}, S = {poly.area:.1f} >= 20 кв.м)'

# Паттерны для классификации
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

def build_osm_audit():
    print("=" * 75)
    print("ГЕНЕРАЦИЯ ПООБЪЕКТНОГО АУДИТА ФИЛЬТРАЦИИ И ВЫБОРКИ OPENSTREETMAP")
    print("=" * 75)

    if not os.path.exists(INPUT_JSON):
        raise FileNotFoundError(f"Файл {INPUT_JSON} не найден.")

    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        raw_items = json.load(f)

    print(f"Загружено записей из депонированного JSON: {len(raw_items)}")

    audit_rows = []
    included_count = 0
    excluded_symmetric = 0
    excluded_small = 0

    for item in raw_items:
        osm_id = str(item.get('osm_id', item.get('id', '')))
        osm_type = str(item.get('osm_type', 'way')).lower() or 'way'
        name = item.get('name', item.get('tags', {}).get('name', 'Без наименования'))
        region = item.get('region', 'Не указан')
        tags = item.get('tags', {})
        coords = item.get('coords', item.get('coordinates', []))

        az, area, ar, lat_c, lon_c, geo_status, geo_reason = calculate_polygon_axis_and_filter(coords, min_ar=1.08)
        conf_cat, ver_status, is_orth, ver_source, ver_basis = classify_confession_item(name, tags)

        if geo_status == 'INCLUDED_IN_SAMPLE':
            included_count += 1
        elif geo_status == 'EXCLUDED_SMALL_FOOTPRINT':
            excluded_small += 1
        elif geo_status == 'EXCLUDED_SYMMETRIC_ASPECT_RATIO':
            excluded_symmetric += 1

        audit_rows.append({
            'OSM_Type': osm_type,
            'OSM_ID': osm_id,
            'Composite_Key': f"{osm_type}_{osm_id}",
            'Building_Name': name,
            'Region': region,
            'Latitude': round(lat_c, 6),
            'Longitude': round(lon_c, 6),
            'Area_sq_m': round(area, 2) if area is not None else 0.0,
            'Aspect_Ratio': round(ar, 3) if ar is not None else 1.0,
            'Calculated_Axis_Azimuth_deg': round(az, 2) if az is not None else None,
            'Stage_1_Geometry_Status': geo_status,
            'Stage_1_Decision_Reason': geo_reason,
            'Confessional_Category': conf_cat,
            'Classification_Status': ver_status,
            'Is_Orthodox_Sacred_Object': is_orth,
            'Classification_Source': ver_source,
            'Classification_Basis': ver_basis
        })

    df_audit = pd.DataFrame(audit_rows)

    # Проверка целостности и уникальности ключей
    assert len(df_audit) == 1737, f"Ожидалось ровно 1737 объектов, получено {len(df_audit)}"
    assert df_audit['Composite_Key'].nunique() == 1737, "Обнаружены дубликаты составных ключей!"
    assert included_count == 1574, f"Ожидалось 1574 включенных храма, получено {included_count}"
    assert (excluded_symmetric + excluded_small) == 163, f"Ожидалось 163 исключенных объекта, получено {excluded_symmetric + excluded_small}"

    df_audit.to_csv(OUTPUT_ITEMIZED_AUDIT_CSV, index=False, encoding='utf-8-sig')
    print(f"Пообъектный журнал аудита (N = {len(df_audit)}) сохранен в: {OUTPUT_ITEMIZED_AUDIT_CSV}")

    # Сводная таблица двухэтапного аудита
    df_inc = df_audit[df_audit['Stage_1_Geometry_Status'] == 'INCLUDED_IN_SAMPLE']
    n_orth_temples = int((df_inc['Classification_Status'] == 'ORTHODOX_TEMPLE_HEURISTIC').sum())
    n_orth_chapels = int((df_inc['Classification_Status'] == 'ORTHODOX_CHAPEL').sum())
    n_unverified = int((df_inc['Classification_Status'] == 'UNVERIFIED_ANONYMOUS').sum())
    n_non_orth_christian = int((df_inc['Classification_Status'] == 'NON_ORTHODOX_CHRISTIAN').sum())
    n_non_christian = int((df_inc['Classification_Status'] == 'NON_CHRISTIAN').sum())
    n_secular = int((df_inc['Classification_Status'] == 'MONASTIC_AUXILIARY_SECULAR').sum())
    n_belltowers = int((df_inc['Classification_Status'] == 'STANDALONE_BELL_TOWER').sum())

    summary_data = [
        {
            'Этап_фильтрации': 'Этап 1: Пространственная семантическая выборка OpenStreetMap',
            'Критерии_отбора': 'building=church / amenity=place_of_worship (lat 41.0-60.5 N)',
            'Объем_на_входе': len(raw_items),
            'Отсеяно_объектов': 0,
            'Остаток_выборки': len(raw_items),
            'Обоснование': 'Депонированный исходный полигональный массив культовых объектов'
        },
        {
            'Этап_фильтрации': 'Этап 2: Геометрическая фильтрация контуров (MRBB)',
            'Критерии_отбора': 'Коэффициент удлинения Aspect Ratio >= 1.08 и Площадь Area >= 20.0 кв. м',
            'Объем_на_входе': len(raw_items),
            'Отсеяно_объектов': excluded_symmetric + excluded_small,
            'Остаток_выборки': included_count,
            'Обоснование': f'Исключение {excluded_small} малых полигонов (S < 20 кв.м) и {excluded_symmetric} центрических/симметричных объемов (AR < 1.08)'
        },
        {
            'Этап_фильтрации': 'Этап 3: Семантическая и функциональная классификация',
            'Критерии_отбора': 'Выделение подвыборок по наименованиям и тегам конфессии',
            'Объем_на_входе': included_count,
            'Отсеяно_объектов': len(df_inc) - n_orth_temples,
            'Остаток_выборки': n_orth_temples,
            'Обоснование': f'Семантически выделено {n_orth_temples} православных храмов. Отдельно классифицированы: {n_orth_chapels} часовен, {n_unverified} анонимных контуров, {n_non_orth_christian} инославных, {n_non_christian} синагог/мечетей, {n_secular} гражданских корпусов, {n_belltowers} отдельно стоящих колоколен'
        }
    ]
    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv(OUTPUT_AUDIT_CSV, index=False, encoding='utf-8-sig')
    print(f"Сводная таблица аудита сохранена в: {OUTPUT_AUDIT_CSV}")
    print("\nРаспределение включенных объектов выборки (N = 1574):")
    print(df_inc['Classification_Status'].value_counts())

if __name__ == '__main__':
    build_osm_audit()
