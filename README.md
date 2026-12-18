# Сравнительный анализ свёрточных и трансформерных детекторов интерактивных элементов веб-интерфейсов

М. Н. Карпенко, НИТУ «МИСИС», кафедра инженерной кибернетики (МПИ-26-1-2).

Набор данных: https://huggingface.co/datasets/kairo153/webgui-elements-detect

## Структура

- `article.tex`, `misisarticle.cls`, `figures/` — текст статьи и иллюстрации.
- `src/` — сбор и фильтрация данных, экспорт в YOLO/COCO, расчёт метрик COCO, построение графиков.
- `notebooks/webgui_sota_benchmark.ipynb` — обучение и оценка YOLO11m, RT-DETR-l, RF-DETR-Base и SAHI.
- `results/` — метрики конфигураций и статистика набора данных (JSON).
