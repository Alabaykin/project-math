# AGENTS.md — TSP Lab

## Назначение проекта

Учебный проект по **задаче коммивояжёра (TSP)** на Python.
Цель — постепенно собрать программу с собственным LP-ориентированным
решением, вводом-выводом данных, визуализацией и анализом устойчивости.

Проект находится в стадии **каркаса с венгерским методом**. Алгоритм
Литтла и полноценный анализ устойчивости ещё не реализованы.

## Текущее состояние (важно не перепутать)

- Реализован **только венгерский метод** — решение задачи о назначениях
  (assignment problem), то есть LP-релаксация TSP.
- Если назначение образует **один цикл** длины `n` — это гамильтонов тур,
  и он оптимален для TSP (нижняя оценка достигнута).
- Если назначение распадается на **несколько подциклов** — это **не тур**,
  а нижняя оценка. Приложение обязано явно предупреждать об этом.
- Алгоритм Литтла (branch-and-bound с исключением подциклов) **пока не
  реализован**. Архитектура под него подготовлена.
- Вкладка «Устойчивость» — **placeholder**. Анализ устойчивости ещё не
  считается.
- Презентация (pptx) пока **не делается** — сначала программа.

## Решения пользователя

- Язык: **Python**.
- GUI: **Qt**, используется **PySide6** (не Tkinter, не Streamlit).
  Если пользователь попросит PyQt6 — API почти совпадает, можно
  переключить импорты.
- Сейчас использовать **только венгерский метод**; алгоритм Литтла
  добавить позже так, чтобы не переписывать UI.
- Анализ устойчивости в перспективе — **полный**: интервалы для рёбер,
  параметрический sweep, Монте-Карло, структурные сценарии.
- Язык интерфейса, документации и сообщений — **русский**.
- Свой код венгерского алгоритма, без чёрного ящика `scipy`/`ortools`
  в качестве основного солвера.
- Код должен быть понятным и защищаемым: в PDF курса указано, что
  полностью сгенерированный ИИ код не принимается. Поэтому важны
  комментарии, модульность и объяснения.

## Структура проекта

```text
app.py                      точка входа (PySide6)
requirements.txt            numpy, matplotlib, PySide6
README.md                   описание, запуск, форматы, расширение
docs/architecture.md        слои и план добавления LittleSolver
docs/session.md             конспект этой сессии разработки
tsp/
  models.py                 City, Instance, Cycle, Solution, SolverOptions,
                            SolverStats, SolverCapabilities, SolutionStatus
  cycles.py                 canonicalize_cycle, extract_cycles
  generate.py               генерация случайных задач, distance_matrix
  io.py                     JSON/CSV, разбор буфера, экспорт решения
  examples.py               встроенные примеры
  solvers/
    base.py                 абстрактный Solver
    registry.py             register_solver / get_solver / solver_infos
    hungarian_algorithm.py  solve_assignment(...) — чистая реализация
    hungarian.py            HungarianSolver — обёртка, зарегистрирована
    __init__.py             импортирует реализации (регистрация)
  ui/
    main_window.py          QMainWindow, меню, вкладки, статусбар
    data_tab.py             данные, генерация, загрузка, вставка, редактор
    solve_tab.py            запуск солвера, результат, визуализация
    sensitivity_tab.py      placeholder анализа устойчивости
    widgets.py              таблицы и matplotlib-холст
    workers.py              SolverWorker в QThread
    theme.py                QSS-тема
tests/
  test_hungarian.py
  test_io.py
```

## Команды

```bash
python3 -m pip install -r requirements.txt
python3 app.py
python3 -m unittest discover -s tests -v
python3 -m compileall -q app.py tsp tests
```

Для headless-проверки UI:

```bash
QT_QPA_PLATFORM=offscreen python3 -c "..."
```

Текущее состояние тестов: **21 тест, все проходят**.

## Архитектурный контракт

`Solver` — общий интерфейс:

```python
class Solver(ABC):
    key: ClassVar[str]
    display_name: ClassVar[str]
    description: ClassVar[str]
    capabilities: ClassVar[SolverCapabilities]

    @abstractmethod
    def solve(self, instance: Instance, options: SolverOptions | None = None) -> Solution: ...
```

UI (`SolveTab`) строит список методов из `solver_infos()` и вызывает
`get_solver(key)`. Поэтому новый солвер появляется в интерфейсе
автоматически после регистрации.

### Как добавить LittleSolver (следующий этап)

1. Создать `tsp/solvers/little.py` с классом-наследником `Solver`,
   декоратором `@register_solver`, ключом `key = "little"`.
2. Указать capabilities:
   - `produces_tour=True`
   - `provides_lower_bound=True`
   - `supports_time_limit=True`
   - `supports_max_nodes=True`
   - `supports_gap_tolerance=True`
   - `supports_cancel=True`
   - `supports_sensitivity=True`
3. Внутри `solve` переиспользовать `solve_assignment(...)` из
   `hungarian_algorithm.py` как нижнюю оценку на узлах B&B.
4. Импортировать `LittleSolver` в `tsp/solvers/__init__.py` —
   он автоматически появится в `QComboBox`.
5. Заполнять `SolverStats`: `nodes_explored`, `nodes_pruned`,
   `assignment_solves`, `max_depth`, `lower_bound`, `gap`.
6. Для досрочной остановки проверять `options.should_cancel()` и
   сообщать прогресс через `options.report("...")`.

`Solution` уже поддерживает:
- `cycles`, `tour`, `is_tour`, `lower_bound`, `gap_percent`;
- `status`: `SolutionStatus.OPTIMAL_TOUR`, `ASSIGNMENT`, `INFEASIBLE`,
  `TIMEOUT`, `ERROR`;
- `stats` и `message`.

`SolverOptions` уже поддерживает:
- `time_limit`, `max_nodes`, `gap_tolerance`, `seed`;
- `cancel_event`, `progress_callback`;
- `should_cancel()`, `report(message)`.

### Важные семантические правила

- `Instance.matrix[i, j] == inf` — запрещённое ребро.
- Диагональ всегда принудительно заменяется на `inf`.
- Отрицательные стоимости запрещены; координаты могут быть
  отрицательными.
- `n == 1` — тривиальный тур `[0]` стоимости `0` (обрабатывается
  отдельно в `HungarianSolver`).
- `Solution.cycles` — циклы перестановки; для тура должен быть ровно
  один цикл длины `n`.
- Нельзя называть решение из нескольких циклов «туром».

## Что делать при изменениях

- Не ломать контракт `Solver` / `Solution` / реестра без необходимости.
- Новые методы решения добавлять через `@register_solver`.
- Для изменений в логике солверов добавлять/обновлять тесты в `tests/`.
- После значимых изменений обновлять `README.md` и `docs/architecture.md`.
- Держать UI отзывчивым: длинные вычисления запускать через `QThread`
  (`SolverWorker`), данные на время поиска блокируются.
- Не добавлять тяжёлые зависимости без необходимости.
- Не реализовывать анализ устойчивости «на подциклах» как будто это тур:
  сначала нужен корректный тур от Литтла.

## Документы

- `README.md` — пользовательское описание и инструкции.
- `docs/architecture.md` — архитектура и подробный план LittleSolver.
- `docs/session.md` — конспект сессии: исходное ТЗ, анализ PDF, решения,
  что реализовано и что осталось.
