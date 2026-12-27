"""Загрузка, сохранение и разбор входных данных."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .generate import distance_matrix
from .models import City, Instance, InstanceError, Solution


_NUMBER_WORDS = {"", "inf", "+inf", "infinity", "∞", "-", "—", "na", "n/a"}


def parse_number(value: Any) -> float:
    """Разбирает число; пустые значения и inf означают запрещённое ребро."""
    if value is None:
        return math.inf
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text or text.lower() in _NUMBER_WORDS:
            return math.inf
        text = text.replace("\u00a0", "").replace(" ", "")
        if "," in text and "." in text:
            # Формат 1,234.56 — запятая как разделитель тысяч.
            text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"Не удалось разобрать число: {value!r}.") from exc
    if math.isnan(number) or (math.isinf(number) and number < 0) or number < 0:
        raise ValueError(f"Недопустимое значение стоимости: {value!r}.")
    return number


def format_number(value: float, *, infinity: str = "∞") -> str:
    if math.isinf(value):
        return infinity
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6g}"


def parse_coordinate(value: Any) -> float:
    """Разбирает координату. В отличие от стоимости, координата может быть отрицательной."""
    if value is None:
        raise ValueError("Координата не задана.")
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text or text.lower() in _NUMBER_WORDS:
            raise ValueError(f"Не удалось разобрать координату: {value!r}.")
        text = text.replace("\u00a0", "").replace(" ", "")
        if "," in text and "." in text:
            text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"Не удалось разобрать координату: {value!r}.") from exc
    if not math.isfinite(number):
        raise ValueError(f"Недопустимая координата: {value!r}.")
    return number


def _split_rows(text: str) -> list[list[str]]:
    lines = [
        line for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        return []
    sample = "\n".join(lines[:8])
    if "\t" in sample:
        delimiter = "\t"
    elif ";" in sample and sample.count(";") >= sample.count(","):
        delimiter = ";"
    elif "," in sample:
        delimiter = ","
    else:
        return [line.split() for line in lines]
    return [row for row in csv.reader(lines, delimiter=delimiter)]


def _is_number_like(value: str) -> bool:
    try:
        parse_number(value)
    except ValueError:
        return False
    return True


def rows_to_matrix(rows: list[list[str]]) -> tuple[np.ndarray, list[str] | None]:
    """Разбирает строки CSV/таблицы в матрицу и, если есть, подписи."""
    cleaned = [[cell.strip() for cell in row] for row in rows]
    if not cleaned:
        raise ValueError("Пустая таблица.")

    first = cleaned[0]
    if len(first) == 1:
        header_like = bool(first[0]) and not _is_number_like(first[0])
    else:
        # Заголовок — это строка, где хотя бы одна ячейка ПОСЛЕ первой
        # не является числом. Если нечисловая только первая ячейка, это
        # скорее строка данных с подписью города.
        header_like = any(cell and not _is_number_like(cell) for cell in first[1:])
    data_start = 1 if header_like else 0
    data_rows = cleaned[data_start:]
    if not data_rows:
        raise ValueError("В таблице нет строк с данными.")

    row_label_candidates = [row[0] if row else "" for row in data_rows]
    nonempty = [value for value in row_label_candidates if value]
    has_row_labels = bool(nonempty) and any(not _is_number_like(value) for value in nonempty)
    if has_row_labels and not all(value for value in row_label_candidates):
        raise ValueError("Не у всех строк таблицы есть подпись города.")

    cell_rows = [row[1:] if has_row_labels else row for row in data_rows]
    n_cols = len(cell_rows[0])
    if n_cols == 0:
        raise ValueError("В таблице нет столбцов с данными.")
    if any(len(row) != n_cols for row in cell_rows):
        raise ValueError("Строки таблицы имеют разную длину.")
    if len(cell_rows) != n_cols:
        raise ValueError(
            f"Матрица должна быть квадратной: строк {len(cell_rows)}, столбцов {n_cols}."
        )

    matrix = np.full((len(cell_rows), n_cols), np.inf, dtype=float)
    for i, row in enumerate(cell_rows):
        for j, value in enumerate(row):
            try:
                matrix[i, j] = parse_number(value)
            except ValueError as exc:
                raise ValueError(
                    f"Ошибка в строке {i + 1}, столбце {j + 1}: {exc}"
                ) from exc
    np.fill_diagonal(matrix, np.inf)

    labels: list[str] | None = None
    if header_like:
        header = first[1:] if has_row_labels else first
        if len(header) == n_cols:
            labels = [value or f"C{j + 1}" for j, value in enumerate(header)]
    if labels is None and has_row_labels:
        labels = [value or f"C{i + 1}" for i, value in enumerate(row_label_candidates)]
    return matrix, labels


def parse_matrix_text(text: str) -> tuple[np.ndarray, list[str] | None]:
    """Разбирает матрицу, вставленную из буфера обмена."""
    rows = _split_rows(text)
    if not rows:
        raise ValueError("Нет данных для разбора.")
    return rows_to_matrix(rows)


def instance_from_dict(data: dict[str, Any]) -> Instance:
    name = str(data.get("name") or "Импортированная задача")
    cities_data = data.get("cities") or []
    cities: list[City] = []
    for index, item in enumerate(cities_data):
        if isinstance(item, str):
            cities.append(City(name=item))
            continue
        if not isinstance(item, dict):
            raise ValueError(f"Некорректное описание города #{index + 1}.")
        city_name = str(item.get("name") or item.get("city") or f"C{index + 1}")
        x_raw = item.get("x")
        y_raw = item.get("y")
        x = None if x_raw in (None, "") else parse_coordinate(x_raw)
        y = None if y_raw in (None, "") else parse_coordinate(y_raw)
        cities.append(City(name=city_name, x=x, y=y))

    matrix_data = data.get("matrix")
    if matrix_data is None:
        if not cities:
            raise ValueError("В JSON нет ни матрицы, ни координат городов.")
        matrix = distance_matrix(cities)
    else:
        rows = matrix_data
        if not isinstance(rows, list) or not rows:
            raise ValueError("Поле matrix должно быть непустым списком строк.")
        parse_rows: list[list[str]] = []
        for row in rows:
            if not isinstance(row, list):
                raise ValueError("Каждая строка matrix должна быть списком.")
            parse_rows.append(["" if value is None else str(value) for value in row])
        matrix, _ = rows_to_matrix(parse_rows)

    if not cities:
        labels = data.get("labels")
        if isinstance(labels, list) and len(labels) == matrix.shape[0]:
            cities = [City(name=str(label)) for label in labels]
        else:
            cities = [City(name=f"C{i + 1}") for i in range(matrix.shape[0])]

    return Instance(
        matrix=matrix,
        name=name,
        cities=cities,
        metadata=dict(data.get("metadata") or {}),
    )


def instance_to_dict(instance: Instance, *, include_matrix: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": instance.name,
        "symmetric": instance.is_symmetric(),
        "cities": [
            {"name": city.name, "x": city.x, "y": city.y}
            for city in instance.cities
        ],
    }
    if include_matrix:
        payload["matrix"] = [
            [None if math.isinf(value) else float(value) for value in row]
            for row in instance.matrix
        ]
    return payload


def load_instance(path: str | Path) -> Instance:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("JSON должен содержать объект с данными задачи.")
        instance = instance_from_dict(data)
        if instance.name == "Импортированная задача":
            instance.name = path.stem
        return instance

    if suffix in {".csv", ".tsv", ".txt"}:
        text = path.read_text(encoding="utf-8-sig")
        rows = _split_rows(text)
        if not rows:
            raise ValueError("Файл пуст.")
        header = [cell.strip().lower() for cell in rows[0]]
        if _looks_like_coordinates_header(header):
            instance = _instance_from_coordinate_rows(rows, path.stem)
            return instance
        matrix, labels = rows_to_matrix(rows)
        cities = (
            [City(name=label) for label in labels]
            if labels
            else [City(name=f"C{i + 1}") for i in range(matrix.shape[0])]
        )
        return Instance(matrix=matrix, name=path.stem, cities=cities)

    raise ValueError(f"Неподдерживаемый формат файла: {path.suffix!r}.")


def _looks_like_coordinates_header(header: list[str]) -> bool:
    return ("x" in header and "y" in header) and any(
        key in header for key in ("name", "city", "город", "название")
    )


def _instance_from_coordinate_rows(rows: list[list[str]], name: str) -> Instance:
    header = [cell.strip().lower() for cell in rows[0]]

    def find(*aliases: str) -> int | None:
        for alias in aliases:
            if alias in header:
                return header.index(alias)
        return None

    name_index = find("name", "city", "город", "название")
    x_index = find("x", "lon", "longitude", "долгота")
    y_index = find("y", "lat", "latitude", "широта")
    if x_index is None or y_index is None:
        raise ValueError("В CSV с координатами нужны столбцы X и Y.")

    cities: list[City] = []
    for row_number, row in enumerate(rows[1:], start=2):
        if not any(cell.strip() for cell in row):
            continue
        try:
            city_name = (
                row[name_index].strip()
                if name_index is not None and name_index < len(row) and row[name_index].strip()
                else f"C{len(cities) + 1}"
            )
            x = parse_coordinate(row[x_index])
            y = parse_coordinate(row[y_index])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Ошибка в строке {row_number}: {exc}") from exc
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"В строке {row_number} не заданы координаты.")
        cities.append(City(name=city_name, x=x, y=y))
    if not cities:
        raise ValueError("В файле нет городов.")
    return Instance(
        matrix=distance_matrix(cities),
        name=name,
        cities=cities,
    )


def save_instance(instance: Instance, path: str | Path) -> None:
    path = Path(path)
    if path.suffix.lower() == ".json":
        with path.open("w", encoding="utf-8") as handle:
            json.dump(instance_to_dict(instance), handle, ensure_ascii=False, indent=2)
        return
    if path.suffix.lower() in {".csv", ".tsv"}:
        save_matrix_csv(instance, path)
        return
    raise ValueError("Сохранить задачу можно в JSON или CSV.")


def save_matrix_csv(instance: Instance, path: str | Path) -> None:
    path = Path(path)
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ";"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=delimiter)
        writer.writerow([""] + instance.labels)
        for i, label in enumerate(instance.labels):
            row = [label]
            for j in range(instance.n):
                value = instance.matrix[i, j]
                row.append("" if math.isinf(value) else f"{value:.17g}")
            writer.writerow(row)


def solution_to_dict(solution: Solution, instance: Instance) -> dict[str, Any]:
    return {
        "instance": instance_to_dict(instance),
        "solver": {
            "key": solution.solver_key,
            "name": solution.solver_name,
        },
        "status": solution.status,
        "message": solution.message,
        "cost": None if math.isinf(solution.cost) else solution.cost,
        "lower_bound": (
            None if solution.lower_bound is None or math.isinf(solution.lower_bound)
            else solution.lower_bound
        ),
        "is_tour": solution.is_tour,
        "gap_percent": solution.gap_percent,
        "cycles": [
            {
                "nodes": list(cycle.nodes),
                "labels": [instance.labels[i] for i in cycle.nodes],
                "length": cycle.length,
                "cost": None if math.isinf(cycle.cost) else cycle.cost,
            }
            for cycle in solution.cycles
        ],
        "tour": list(solution.tour) if solution.tour is not None else None,
        "assignment": list(solution.assignment) if solution.assignment is not None else None,
        "stats": solution.stats.as_dict(),
        "metadata": dict(solution.metadata),
    }


def save_solution(solution: Solution, instance: Instance, path: str | Path) -> None:
    path = Path(path)
    if path.suffix.lower() == ".json":
        with path.open("w", encoding="utf-8") as handle:
            json.dump(
                solution_to_dict(solution, instance),
                handle,
                ensure_ascii=False,
                indent=2,
            )
        return
    if path.suffix.lower() in {".csv", ".tsv"}:
        save_solution_csv(solution, instance, path)
        return
    raise ValueError("Решение можно сохранить в JSON или CSV.")


def save_solution_csv(solution: Solution, instance: Instance, path: str | Path) -> None:
    path = Path(path)
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ";"
    labels = instance.labels
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=delimiter)
        writer.writerow(
            ["cycle", "step", "from_index", "from_city", "to_index", "to_city", "cost"]
        )
        for cycle_index, cycle in enumerate(solution.cycles, start=1):
            nodes = cycle.nodes
            for step, start in enumerate(nodes, start=1):
                end = nodes[step % len(nodes)]
                value = instance.matrix[start, end]
                writer.writerow(
                    [
                        cycle_index,
                        step,
                        start + 1,
                        labels[start],
                        end + 1,
                        labels[end],
                        "" if math.isinf(value) else format_number(value),
                    ]
                )


def matrix_to_text(matrix: np.ndarray) -> str:
    """Текст матрицы для диалога вставки/предпросмотра."""
    buffer = io.StringIO()
    for row in matrix:
        buffer.write(
            "\t".join(
                "∞" if math.isinf(value) else f"{value:.17g}"
                for value in row
            )
        )
        buffer.write("\n")
    return buffer.getvalue()
