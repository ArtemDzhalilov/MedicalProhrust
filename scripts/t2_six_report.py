"""Recompute rank statistics and operating points independently from saved predictions."""

import csv
import json
from pathlib import Path

import numpy as np

from scripts.t2_six import CENTERS, KEYS, META, OUT, digest, selection


def main():
    lookup = {k.split("_")[0]: k for k in selection()}
    with (META / "marksheet.csv").open() as fp:
        grades = {
            r["patient_id"] + "_" + r["study_id"]: int(r["case_ISUP"]) for r in csv.DictReader(fp)
        }
    doc = [
        "# Один вход T2. Шесть проверок на PI-CAI",
        "[Протокол](t2_six_protocol.md) · [Код](../scripts/t2_six.py) · [Зафиксированные модели](../outputs/t2_six/frozen.json) · [Вся выборка](../outputs/t2_six/full.json) · [Ранние группы](../outputs/t2_six/pilot.json)",
        "Основная проверка не подтвердила прирост. У 832 дополнительных пациентов разница AUROC GPA и T2 равна −0,0303 (парный 95% ДИ −0,0622…+0,0014). После переобучения для межцентровой оценки всех 1476 пациентов разница составила +0,0003 (−0,0156…+0,0156). Не доказано ни преимущество, ни эквивалентность.",
        "Вход при прогнозировании только T2. T2 — родная голова, bag — три бутстреп-головы T2, PW — парный Procrustes. ADC и HBV в строках означают добавление одной соответствующей головы к T2 через GPA. Остальные переносы используют все три головы. AUROC усреднена поровну между центрами. Число пропусков суммируется. В каждом столбце 70–95% для всех моделей зафиксировано общее число ложных тревог по каждому центру. В столбце «Прежн.» это число задаёт собственный порог T2 как в предыдущем опыте. Оценка ретроспективная. ISUP ≥3 сравнивается со всеми ISUP <3 на неизменных оценках риска.",
    ]
    table = []
    for mode in ("frozen", "full", "pilot"):
        r = json.loads((OUT / (mode + ".json")).read_text())
        assert digest(OUT / (mode + ".npz")) == r["run"]["sha"]
        with np.load(OUT / (mode + ".npz")) as f:
            assert len(set(f["ids"])) == len(f["ids"])
            for group in ["A", "B"] if mode == "pilot" else [mode]:
                sl = {"A": slice(295), "B": slice(295, None)}.get(group, slice(None))
                ids = f["ids"][sl]
                site = f["site"][sl]
                p = f["pred"][:, sl]
                g = np.array([grades[lookup[k]] for k in ids])
                d = r[group]
                assert (
                    len(ids) == d["n"]
                    and (g >= 2).sum() == d["positive"]
                    and (g >= 3).sum() == d["high"]
                )
                if mode == "frozen":
                    assert set(ids).isdisjoint(
                        {v.stem[:5] for v in Path("outputs/five_hypotheses/volume").glob("*.npz")}
                    )
                    q = json.loads((OUT / "pilot.json").read_text())
                    np.testing.assert_allclose(
                        [v["thresholds"] for v in r["run"]["cuts"].values()],
                        [v["thresholds"] for v in q["run"]["cuts"].values()],
                    )
                for field, cut in [("auc", 2), ("high_auc", 3)]:
                    a = []
                    for c in CENTERS:
                        delta = (
                            p[:, (site == c) & (g >= cut), None]
                            - p[:, None, (site == c) & (g < cut)]
                        )
                        a.append((delta > 0).mean((1, 2)) + 0.5 * (delta == 0).mean((1, 2)))
                    np.testing.assert_allclose(
                        np.mean(a, 0), [d["models"][k][field][0] for k in KEYS]
                    )
                doc.extend(
                    [
                        f"## {group} · {len(ids)} пациентов, {d['positive']} с ISUP ≥2, {d['high']} с ISUP ≥3",
                        "Медиана AUROC 30 дополнительных троек T2 — %.4f." % d["bag_median"],
                        "|Метод|AUROC|AUROC ≥3|Проп. 70%|80%|90%|95%|Прежн.|Проп. ≥3 при 80%|\n|---|---|---|---|---|---|---|---|---|",
                    ]
                )
                for j, k in enumerate(KEYS):
                    m = d["models"][k]
                    vals = []
                    for spec in (70, 80, 90, 95, "prior", "train80"):
                        pred = np.zeros(len(ids), bool)
                        for c in CENTERS:
                            sel = site == c
                            neg = sel & (g < 2)
                            if spec == "train80":
                                pred[sel] = p[j, sel] > r["run"]["cuts"][c]["thresholds"][j]
                            elif spec == "prior" and j == 0:
                                pred[sel] = f["native"][sl][sel]
                            else:
                                fp = (
                                    int(f["native"][sl][neg].sum())
                                    if spec == "prior"
                                    else int((100 - spec) * neg.sum() // 100)
                                )
                                pred[sel] = (
                                    np.searchsorted(np.sort(p[j, neg]), p[j, sel], side="left")
                                    >= neg.sum() - fp
                                )
                        z = m[str(spec)]
                        assert [
                            int(pred[g < 2].sum()),
                            int((~pred[g >= 2]).sum()),
                            int((~pred[g >= 3]).sum()),
                        ] == [z["fp"], z["miss"], z["high_miss"]]
                        vals.append(z["miss"])
                        table.append(
                            [
                                group,
                                k,
                                spec,
                                m["auc"][0],
                                m["high_auc"][0],
                                m["high_vs_low"][0],
                                z["fp"],
                                z["miss"],
                                1 - z["miss"] / d["positive"],
                                z["high_miss"],
                                1 - z["high_miss"] / d["high"],
                            ]
                        )
                    doc.append(
                        "|"
                        + "|".join(
                            map(
                                str,
                                [
                                    k,
                                    round(m["auc"][0], 4),
                                    round(m["high_auc"][0], 4),
                                    *vals[:5],
                                    m["80"]["high_miss"],
                                ],
                            )
                        )
                        + "|"
                    )
                doc.append(
                    "Ложные тревоги для 70%, 80%, 90%, 95% и прежнего порога соответственно — "
                    + ", ".join(str(m[s]["fp"]) for s in ("70", "80", "90", "95", "prior"))
                    + "."
                )
    doc.extend(
        [
            "## Интерпретация",
            "В режиме прежнего порога на полной выборке GPA пропустил 135 вместо 144 при 584 ложных тревогах из 1057. При более высокой специфичности улучшение исчезает. Если определять пороги только на обучении для специфичности 80%, на полной оценке получаем 158 ложных тревог у обеих моделей и 337 пропусков у GPA против 325 у T2. Эти пороги не обеспечивают заданную специфичность при переносе.",
            "Группы A и B многократно анализировались. Блок 832 не участвовал в выборе текущей архитектуры, но вся PI-CAI ранее исследовалась в проекте. Проверка внутренняя. Оценка на 1476 включает эти же 832 случая. Пересечение с предобучением не исключено. Все дополнительные сравнения поисковые. Прежние и новые признаки разделены по ID, хеши томов уникальны внутри каждой серии. AUROC сверены прямым сравнением пар, пропуски проверены по рангам.",
            "Воспроизведение из MedicalProhrust при наличии исходных кэшей",
            "```sh\n.venv/bin/python -m scripts.t2_expand\n.venv/bin/python -m scripts.t2_six pilot\n.venv/bin/python -m scripts.t2_six frozen\n.venv/bin/python -m scripts.t2_six full\n.venv/bin/python -m scripts.t2_six_report\n```",
        ]
    )
    Path("docs/t2_six_results.md").write_text("\n".join(doc))
    with (OUT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "group",
                "method",
                "specificity_target",
                "AUROC",
                "AUROC_ISUP3",
                "AUROC_ISUP3_vs_0_1",
                "FP",
                "FN",
                "sensitivity",
                "FN_ISUP3",
                "sensitivity_ISUP3",
            ]
        )
        writer.writerows(table)
    print(len(table), "verified")


if __name__ == "__main__":
    main()
