"""Render a training run's learning curves and model summary."""

import csv
from html import escape
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

OUTCOME_LABELS = {"seat_1_win": "Seat 1 win", "seat_2_win": "Seat 2 win", "draw": "Draw"}


def write_loss_csv(path: Path, report: dict) -> None:
    refit = {row["epoch"]: row for row in report.get("refit_history", [])}
    auxiliary = report["training"].get("game_length_auxiliary", False)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "epoch", "train_log_loss", "validation_log_loss", "validation_base_rate_log_loss",
            "selected", "refit_train_log_loss",
            *(("train_game_length_log_loss", "refit_game_length_log_loss") if auxiliary else ()),
        ))
        for entry in report["history"]:
            validation = entry["validation"]
            validation_loss = baseline_loss = None
            if validation is not None:
                validation_loss = validation["log_loss"]
                baseline_loss = validation["base_rate_log_loss"]
            refit_entry = refit.get(entry["epoch"], {})
            auxiliary_losses = (
                entry.get("train_game_length_log_loss"),
                refit_entry.get("train_game_length_log_loss"),
            ) if auxiliary else ()
            writer.writerow((
                entry["epoch"], entry["train_log_loss"], validation_loss, baseline_loss,
                int(entry["epoch"] == report["selected_epoch"]),
                refit_entry.get("train_log_loss"),
                *auxiliary_losses,
            ))


def write_loss_plot(path: Path, report: dict) -> None:
    history = report["history"]
    epochs = [entry["epoch"] for entry in history]
    selected_epoch = report["selected_epoch"]
    selected = history[selected_epoch - 1]
    using_cv = bool(report.get("folds"))
    figure = Figure(figsize=(9.2, 4.8), dpi=180, facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot()
    axis.plot(
        epochs,
        [entry["train_log_loss"] for entry in history],
        color="#285387",
        linewidth=2.1,
        label="Fold training" if using_cv else "Training",
    )
    selected_loss = selected["train_log_loss"]
    if selected["validation"] is not None:
        axis.plot(
            epochs,
            [entry["validation"]["log_loss"] for entry in history],
            color="#117566",
            linewidth=2.1,
            label="Out-of-fold validation" if using_cv else "Validation",
        )
        axis.axhline(
            selected["validation"]["base_rate_log_loss"],
            color="#596476",
            linestyle="--",
            linewidth=1.3,
            label="Constant baseline on validation",
        )
        selected_loss = selected["validation"]["log_loss"]

    axis.axvline(selected_epoch, color="#dbb589", linewidth=1, zorder=0)
    axis.scatter(selected_epoch, selected_loss, color="#a64a13", edgecolor="white", s=55, zorder=5)
    axis.set(
        xlabel="Epoch",
        ylabel="Multiclass log loss",
        xlim=(epochs[0] - 0.5, epochs[-1] + 0.5),
    )
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    axis.tick_params(colors="#334155", labelsize=9, length=0, pad=6)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#cbd5e1")
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, borderaxespad=0)
    figure.text(
        0.10, 0.94, "Fairness CNN log loss by epoch", size=17, weight="bold", color="#17263b"
    )
    figure.text(
        0.10, 0.887, "Lower values indicate better probability forecasts", size=10, color="#46546a"
    )
    figure.text(
        0.97,
        0.887,
        f"Saved epoch {selected_epoch} · {selected_loss:.3f}",
        ha="right",
        size=10,
        weight="bold",
        color="#85370d",
    )
    figure.subplots_adjust(left=0.10, right=0.97, top=0.79, bottom=0.15)
    figure.savefig(path)


def write_model_report(path: Path, report: dict, parameters: int) -> None:
    training = report["training"]
    views_per_map = training.get("views_per_map", 1)
    augmentation_note = ""
    if views_per_map > 1:
        augmentation_note = (
            f"<p>Training uses {views_per_map} views per map from rotations and reflections.</p>"
        )
    if training.get("average_orientations"):
        augmentation_note += "<p>Evaluation averages probabilities over eight orientations.</p>"
    elif views_per_map > 1:
        augmentation_note += "<p>Validation and test use the recorded orientation.</p>"
    if training.get("seat_symmetry"):
        augmentation_note += "<p>Relabeling seats swaps their predicted win probabilities.</p>"
    if training.get("village_pooling"):
        augmentation_note += "<p>Village pooling summarizes likely and contested sites.</p>"
    if training.get("game_length_auxiliary"):
        threshold = training["long_game_threshold_rounds"]
        weight = training["game_length_loss_weight"]
        augmentation_note += (
            f"<p>An auxiliary training loss with weight {weight:g} predicts reaching round "
            f"{threshold}. Outcome evaluation uses outcome probabilities.</p>"
        )
    config = report["game_config"]
    channels = len(report["board_channels"])
    player_features = len(report["player_features"])
    feature_schema = escape(report["feature_schema"])
    selected_epoch = report["selected_epoch"]
    validation = report["history"][selected_epoch - 1]["validation"]
    test = report["test"]
    fold_count = len(report.get("folds", []))
    validation_label = "Out-of-fold validation" if fold_count else "Validation"
    evaluation_note = "The test set is evaluated with the saved checkpoint after epoch selection."
    if fold_count:
        evaluation_note = (
            f"Epoch selection uses {fold_count} layout-family folds. The saved model is refit "
            "on all development maps for the selected number of epochs before test evaluation."
        )
    splits = report["splits"]
    split_rows = "".join(
        f"<tr><th scope='row'>{name.title()}</th><td>{len(split['layout_families'])}</td>"
        f"<td>{split['maps']}</td><td>{split['games']}</td>"
        + "".join(f"<td>{split['outcomes'][name]}</td>" for name in report["outcomes"])
        + "</tr>"
        for name, split in splits.items()
    )
    score_rows = "".join(
        f"<tr><th scope='row'>{name}</th>"
        + "".join(
            f"<td>{scores[key]:.3f}</td>"
            for key in (
                "log_loss",
                "base_rate_log_loss",
                "brier_score",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            )
        )
        + "</tr>"
        for name, scores in ((validation_label, validation), ("Test", test))
        if scores is not None
    )
    if test is not None:
        delta = test["log_loss"] - test["base_rate_log_loss"]
        lead = (
            f"The saved CNN scored <strong>{test['log_loss']:.3f}</strong> test log loss and "
            f"the constant baseline scored <strong>{test['base_rate_log_loss']:.3f}</strong>."
        )
        if delta:
            direction = "higher" if delta > 0 else "lower"
            lead += f" The CNN's loss was {abs(delta):.3f} {direction}."
    else:
        lead = "The available layout families support a training run with no held-out test split."

    evaluation = "<p>This run used a single layout family for training.</p>"
    if score_rows:
        evaluation = f"""<div class="table"><table><thead><tr><th scope="col">Split</th>
            <th scope="col">Log loss</th><th scope="col">Baseline log loss</th>
            <th scope="col">Brier</th><th scope="col">Accuracy</th>
            <th scope="col">Macro precision</th><th scope="col">Macro recall</th>
            <th scope="col">Macro F1</th></tr></thead><tbody>{score_rows}</tbody></table></div>
            <p>The baseline uses training outcome frequencies with one added count per class.
            Log loss and multiclass Brier score give each map equal weight.</p>"""
    draw_rows = "".join(
        f"<tr><th scope='row'>{name}</th>"
        f"<td>{draws['mean_probability']:.1%}</td><td>{draws['observed_rate']:.1%}</td>"
        f"<td>{draws['brier_score']:.3f}</td><td>{draws['average_precision']:.3f}</td></tr>"
        for name, scores in ((validation_label, validation), ("Test", test))
        if scores is not None and (draws := scores.get("draw_probabilities"))
    )
    if draw_rows:
        evaluation += f"""<h2>Draw probabilities</h2><div class="table"><table><thead><tr>
            <th scope="col">Split</th><th scope="col">Mean prediction</th>
            <th scope="col">Observed draws</th><th scope="col">Draw Brier</th>
            <th scope="col">Average precision</th></tr></thead><tbody>{draw_rows}</tbody></table>
            </div><p>Each recorded game contributes to these draw scores.</p>"""

    detail = ""
    scores = test if test is not None else validation
    if scores is not None:
        scope = "Test" if test is not None else validation_label
        labels = [OUTCOME_LABELS[name] for name in report["outcomes"]]
        class_rows = "".join(
            f"<tr><th scope='row'>{OUTCOME_LABELS[name]}</th><td>{row['precision']:.3f}</td>"
            f"<td>{row['recall']:.3f}</td><td>{row['f1']:.3f}</td><td>{row['support']}</td></tr>"
            for name, row in scores["per_outcome"].items()
        )
        matrix_columns = "".join(f"<th scope='col'>{label}</th>" for label in labels)
        matrix_rows = "".join(
            f"<tr><th scope='row'>{label}</th>" + "".join(f"<td>{n}</td>" for n in row) + "</tr>"
            for label, row in zip(labels, scores["confusion_matrix"], strict=True)
        )
        detail = f"""<div class="tables"><section><h2>{scope} outcomes</h2><div class="table">
            <table><thead><tr><th scope="col">Outcome</th><th scope="col">Precision</th>
            <th scope="col">Recall</th><th scope="col">F1</th><th scope="col">Games</th>
            </tr></thead>
            <tbody>{class_rows}</tbody></table></div></section>
            <section><h2>{scope} confusion matrix</h2><div class="table"><table><thead><tr>
            <th scope="col">Actual / predicted</th>{matrix_columns}</tr></thead>
            <tbody>{matrix_rows}</tbody></table></div></section></div>
            <p>Classification uses the highest-probability outcome for each map and counts every
            game on that map. Macro metrics average all three outcomes equally. Undefined
            per-outcome scores are recorded as zero.</p>"""

    selection = (
        f"minimum {validation_label.lower()} log loss"
        if validation is not None else "the final training epoch"
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Polytopia fairness CNN model report</title>
<style>
body {{ margin: 0 auto; max-width: 62rem; padding: 2.5rem 1.25rem; color: #17263b;
       font: 1rem/1.55 system-ui, sans-serif; background: #fff; }}
h1 {{ margin: 0 0 .45rem; line-height: 1.08; font-size: clamp(2rem, 5vw, 3rem); }}
h2 {{ margin: 1.5rem 0 .5rem; font-size: 1.25rem; }}
p {{ margin: .55rem 0 1rem; }}
a {{ color: #285387; }}
.lead {{ font-size: 1.12rem; max-width: 55rem; }}
.table {{ overflow-x: auto; }}
.tables {{ display: grid; gap: 1.3rem;
           grid-template-columns: repeat(auto-fit, minmax(min(100%, 27rem), 1fr)); }}
table {{ border-collapse: collapse; width: 100%; font-size: .92rem;
         font-variant-numeric: tabular-nums; }}
th, td {{ padding: .45rem .65rem; border-bottom: 1px solid #d9e1ea; text-align: right; }}
th:first-child {{ text-align: left; }}
thead {{ background: #edf4f8; }}
figure {{ margin: 1.15rem 0; }}
img {{ display: block; width: 100%; max-width: 58rem; height: auto; }}
figcaption {{ font-size: .92rem; color: #46546a; }}
</style></head>
<body><main><header><h1>Polytopia fairness CNN</h1><p class="lead">{lead}</p></header>
<figure><img src="log-loss.png" width="1656" height="864"
 alt="Training and available validation log loss by epoch with the saved epoch marked.">
<figcaption>Epoch {selected_epoch} of {training["epochs"]} was saved using {selection}.
 Training loss is recorded during optimization. Validation loss is evaluated at the end of each
 epoch.</figcaption></figure>
<h2>Model and data</h2>
<p>The CNN predicts seat 1 win, seat 2 win, and draw probabilities from {channels} pre-action board
 planes, {player_features} features per seat, and the first moving seat. It uses the
 <code>{feature_schema}</code> feature schema and has {parameters:,} trainable parameters.
 The dataset contains {escape(config["tribe"])} mirror self-play on {config["board_size"]} ×
 {config["board_size"]} {escape(config["map_type"].title())} maps under a
 {config["round_cap"]}-round cap.
 Games on the same layout family stay together.</p>
<div class="table"><table><thead><tr><th scope="col">Split</th><th scope="col">Layout families</th>
<th scope="col">Maps</th><th scope="col">Games</th><th scope="col">Seat 1 wins</th>
<th scope="col">Seat 2 wins</th><th scope="col">Draws</th></tr></thead>
<tbody>{split_rows}</tbody></table></div>
<h2>Evaluation at the saved epoch</h2>{evaluation}{detail}
<h2>Training settings</h2><p>AdamW with learning rate {training["learning_rate"]:g}, batch size
 {training["batch_size"]} maps, and seed {training["seed"]} on {escape(training["device"].upper())}
 using PyTorch {escape(training["torch_version"])}.</p>
{augmentation_note}
<p>Results describe this self-play configuration and split. {evaluation_note}</p>
<p><a href="log-loss.csv">Per-epoch log loss (CSV)</a> ·
 <a href="metrics.json">Full metrics and split membership</a> ·
 <a href="model.pt">Model checkpoint</a></p>
</main></body></html>
"""
    path.write_text(page, encoding="utf-8")
