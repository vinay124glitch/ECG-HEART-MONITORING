"""
visualization.py — Plotly Chart Factories for Smart ECG Dashboard
==================================================================
All interactive and static chart generation lives here.
Returns Plotly Figure objects that Streamlit renders with st.plotly_chart().

Charts provided
---------------
  plot_ecg_waveform()        — zoomable/pannable ECG signal with R-peak markers
  plot_heartbeat_window()    — single segmented heartbeat
  plot_preprocessing_steps() — 4-panel preprocessing comparison
  plot_class_distribution()  — doughnut / bar chart of class counts
  plot_confusion_matrix()    — annotated heatmap
  plot_roc_curves()          — per-class ROC with AUC legend
  plot_training_history()    — accuracy and loss curves
  plot_probability_gauge()   — semicircular confidence gauge
  plot_risk_gauge()          — 0-100 risk score gauge
  plot_prediction_timeline() — history line chart

Author  : Smart ECG Engineering Team
License : MIT (Educational Use)
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from config import (
    CLASS_LABELS, CLASS_NAMES, CLASS_COLORS,
    ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, ACCENT_AMBER,
    DARK_BG, DARK_SURFACE, DARK_CARD, DARK_TEXT, DARK_MUTED,
    SAMPLING_RATE,
)

# ---------------------------------------------------------------------------
# SHARED LAYOUT HELPER
# ---------------------------------------------------------------------------

def _dark_layout(**kwargs) -> dict:
    """Returns a dark-mode Plotly layout dict merged with caller kwargs."""
    base = dict(
        paper_bgcolor=DARK_SURFACE,
        plot_bgcolor="#0A0F1D",
        font=dict(color=DARK_TEXT, family="Inter, sans-serif", size=12),
        margin=dict(l=50, r=30, t=50, b=40),
        legend=dict(
            bgcolor="rgba(15,23,42,0.85)",
            bordercolor=ACCENT_CYAN,
            borderwidth=1,
        ),
    )
    base.update(kwargs)
    return base


# ---------------------------------------------------------------------------
# 1. ECG WAVEFORM
# ---------------------------------------------------------------------------

def plot_ecg_waveform(
    signal:        np.ndarray,
    sampling_rate: int  = SAMPLING_RATE,
    r_peaks:       list | None = None,
    title:         str  = "ECG Signal Waveform",
    height:        int  = 320,
) -> go.Figure:
    """
    Produces a zoomable, pannable interactive ECG waveform.

    Parameters
    ----------
    signal        : 1-D preprocessed ECG signal array.
    sampling_rate : Hz (default 360).
    r_peaks       : list of R-peak sample indices (optional).
    title         : plot title string.
    height        : figure height in pixels.

    Returns
    -------
    go.Figure
    """
    t = np.arange(len(signal)) / sampling_rate

    fig = go.Figure()

    # ECG trace
    fig.add_trace(go.Scatter(
        x=t, y=signal,
        mode="lines",
        line=dict(color=ACCENT_CYAN, width=1.4),
        name="Filtered ECG",
    ))

    # R-peaks overlay
    if r_peaks is not None and len(r_peaks) > 0:
        valid = [p for p in r_peaks if p < len(signal)]
        fig.add_trace(go.Scatter(
            x=[t[p] for p in valid],
            y=[signal[p] for p in valid],
            mode="markers",
            marker=dict(color=ACCENT_RED, size=7, symbol="circle"),
            name="R-Peaks",
        ))

    fig.update_layout(
        **_dark_layout(
            title=dict(text=title, font=dict(size=14, color="#FFFFFF")),
            xaxis=dict(
                title="Time (seconds)",
                color=DARK_MUTED,
                gridcolor="rgba(255,255,255,0.06)",
                showspikes=True,
                spikecolor=ACCENT_CYAN,
            ),
            yaxis=dict(
                title="Normalised Amplitude",
                color=DARK_MUTED,
                gridcolor="rgba(255,255,255,0.06)",
            ),
            height=height,
            dragmode="pan",
        )
    )
    fig.update_xaxes(rangeslider=dict(visible=True, bgcolor="#0A0F1D"))
    return fig


# ---------------------------------------------------------------------------
# 2. SINGLE HEARTBEAT WINDOW
# ---------------------------------------------------------------------------

def plot_heartbeat_window(
    beat_window: np.ndarray,
    label:       str = "Heartbeat Window",
    color:       str = ACCENT_GREEN,
) -> go.Figure:
    """Single 180-sample beat segment plot."""
    fig = go.Figure(go.Scatter(
        x=list(range(len(beat_window))),
        y=beat_window,
        mode="lines",
        line=dict(color=color, width=2),
        fill="tozeroy",
        fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.08)",
    ))
    fig.update_layout(**_dark_layout(
        title=dict(text=label, font=dict(size=13, color="#FFFFFF")),
        xaxis=dict(title="Sample Index", color=DARK_MUTED,
                   gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="Amplitude", color=DARK_MUTED,
                   gridcolor="rgba(255,255,255,0.05)"),
        height=240,
        showlegend=False,
    ))
    return fig


# ---------------------------------------------------------------------------
# 3. PREPROCESSING STEPS (4-panel)
# ---------------------------------------------------------------------------

def plot_preprocessing_steps(steps: dict, sampling_rate: int = SAMPLING_RATE) -> go.Figure:
    """
    Creates a 4-row subplot showing each preprocessing stage.

    Parameters
    ----------
    steps : dict with keys 'raw', 'bandpass', 'baseline_removed', 'normalized'
    """
    labels  = ["Raw Signal", "After Bandpass Filter",
               "After Baseline Removal", "Normalized (Z-Score)"]
    keys    = ["raw", "bandpass", "baseline_removed", "normalized"]
    colors  = [ACCENT_AMBER, ACCENT_CYAN, "#775DD0", ACCENT_GREEN]

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        subplot_titles=labels,
                        vertical_spacing=0.06)

    for i, (key, lbl, col) in enumerate(zip(keys, labels, colors), start=1):
        sig = steps.get(key, np.zeros(10))
        t   = np.arange(len(sig)) / sampling_rate
        fig.add_trace(go.Scatter(
            x=t, y=sig, mode="lines",
            line=dict(color=col, width=1.2),
            name=lbl,
        ), row=i, col=1)

    fig.update_layout(
        **_dark_layout(
            height=700,
            title=dict(text="Signal Preprocessing Pipeline",
                       font=dict(size=15, color="#FFFFFF")),
        )
    )
    fig.update_annotations(font_color=DARK_MUTED, font_size=11)
    for i in range(1, 5):
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", row=i, col=1)
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", row=i, col=1,
                         tickfont=dict(color=DARK_MUTED))
    return fig


# ---------------------------------------------------------------------------
# 4. CLASS DISTRIBUTION  (doughnut + bar)
# ---------------------------------------------------------------------------

def plot_class_distribution(class_counts: dict, chart_type: str = "donut") -> go.Figure:
    """
    Visualizes beat class distribution.

    Parameters
    ----------
    class_counts : dict mapping class symbol → count
    chart_type   : 'donut' or 'bar'
    """
    labels  = [CLASS_NAMES.get(k, k) for k in class_counts]
    values  = list(class_counts.values())
    colors  = [CLASS_COLORS.get(k, "#FFFFFF") for k in class_counts]

    if chart_type == "donut":
        fig = go.Figure(go.Pie(
            labels=labels, values=values,
            hole=0.55,
            marker=dict(colors=colors, line=dict(color="#070A13", width=2)),
            textinfo="percent+label",
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
        ))
    else:
        fig = go.Figure(go.Bar(
            x=list(class_counts.keys()), y=values,
            marker=dict(color=colors, line=dict(color="#070A13", width=1)),
            text=values, textposition="outside",
            hovertemplate="<b>%{x}</b>: %{y} beats<extra></extra>",
        ))

    fig.update_layout(**_dark_layout(
        title=dict(text="Beat Class Distribution", font=dict(size=14, color="#FFFFFF")),
        height=340,
    ))
    return fig


# ---------------------------------------------------------------------------
# 5. CONFUSION MATRIX
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm: np.ndarray, class_labels: list = CLASS_LABELS) -> go.Figure:
    """
    Annotated heatmap confusion matrix.

    Parameters
    ----------
    cm            : square np.ndarray of confusion matrix values.
    class_labels  : list of class label strings.
    """
    # Normalise for colour, keep raw for annotation
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    annotations = []
    for i in range(len(class_labels)):
        for j in range(len(class_labels)):
            annotations.append(dict(
                x=j, y=i,
                text=str(cm[i, j]),
                showarrow=False,
                font=dict(color="white" if cm_norm[i, j] > 0.4 else "#0F172A", size=14),
            ))

    fig = go.Figure(go.Heatmap(
        z=cm_norm,
        x=class_labels,
        y=class_labels,
        colorscale="Blues",
        showscale=True,
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z:.0%}<extra></extra>",
    ))
    fig.update_layout(
        **_dark_layout(
            title=dict(text="Confusion Matrix", font=dict(size=14, color="#FFFFFF")),
            annotations=annotations,
            xaxis=dict(title="Predicted Class", color=DARK_MUTED),
            yaxis=dict(title="True Class", color=DARK_MUTED, autorange="reversed"),
            height=380,
        )
    )
    return fig


# ---------------------------------------------------------------------------
# 6. ROC CURVES
# ---------------------------------------------------------------------------

def plot_roc_curves(roc_data: dict) -> go.Figure:
    """
    Multi-class ROC curve plot.

    Parameters
    ----------
    roc_data : dict mapping class_label → {'fpr': [...], 'tpr': [...], 'auc': float}
    """
    fig = go.Figure()

    # Diagonal reference line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color="gray", dash="dash", width=1),
        name="Random Classifier",
        showlegend=True,
    ))

    for cls, data in roc_data.items():
        color = CLASS_COLORS.get(cls, "#FFFFFF")
        fig.add_trace(go.Scatter(
            x=data["fpr"],
            y=data["tpr"],
            mode="lines",
            line=dict(color=color, width=2),
            name=f"{cls} — AUC={data['auc']:.3f}",
            hovertemplate=f"FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra>{cls}</extra>",
        ))

    fig.update_layout(**_dark_layout(
        title=dict(text="ROC Curves (One-vs-Rest)", font=dict(size=14, color="#FFFFFF")),
        xaxis=dict(title="False Positive Rate", range=[0, 1], color=DARK_MUTED,
                   gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="True Positive Rate", range=[0, 1], color=DARK_MUTED,
                   gridcolor="rgba(255,255,255,0.05)"),
        height=380,
    ))
    return fig


# ---------------------------------------------------------------------------
# 7. TRAINING HISTORY
# ---------------------------------------------------------------------------

def plot_training_history(history: dict) -> go.Figure:
    """
    Two-panel accuracy / loss training curves.

    Parameters
    ----------
    history : dict with keys 'accuracy', 'val_accuracy', 'loss', 'val_loss'
              (as lists of per-epoch values).  RF models use None for val.
    """
    epochs = list(range(1, len(history.get("accuracy", [])) + 1))
    fig    = make_subplots(rows=1, cols=2,
                           subplot_titles=["Accuracy per Epoch", "Loss per Epoch"])

    for key, color, row in [
        ("accuracy",     ACCENT_GREEN, 1),
        ("val_accuracy", ACCENT_CYAN,  1),
        ("loss",         ACCENT_RED,   2),
        ("val_loss",     ACCENT_AMBER, 2),
    ]:
        vals = history.get(key)
        if vals:
            label = key.replace("_", " ").title()
            fig.add_trace(go.Scatter(
                x=epochs, y=vals,
                mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=5),
                name=label,
            ), row=1, col=row)

    fig.update_layout(**_dark_layout(
        height=320,
        title=dict(text="Model Training History", font=dict(size=14, color="#FFFFFF")),
    ))
    fig.update_annotations(font_color=DARK_MUTED, font_size=11)
    for r in range(1, 3):
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", row=1, col=r)
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", row=1, col=r,
                         tickfont=dict(color=DARK_MUTED))
    return fig


# ---------------------------------------------------------------------------
# 8. CONFIDENCE GAUGE
# ---------------------------------------------------------------------------

def plot_confidence_gauge(confidence: float, class_label: str = "N") -> go.Figure:
    """
    Semicircular gauge showing model confidence (0–100 %).

    Parameters
    ----------
    confidence  : float 0–100
    class_label : AAMI symbol used to colour the gauge bar
    """
    color = CLASS_COLORS.get(class_label, ACCENT_CYAN)
    fig   = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence,
        number=dict(suffix="%", font=dict(size=28, color=color)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=DARK_MUTED,
                      tickfont=dict(color=DARK_MUTED)),
            bar=dict(color=color, thickness=0.25),
            bgcolor="#0A0F1D",
            bordercolor="#1E293B",
            steps=[
                dict(range=[0,   50], color="#1E293B"),
                dict(range=[50,  75], color="#1a2a1a"),
                dict(range=[75, 100], color="#0a1a0a"),
            ],
            threshold=dict(line=dict(color=ACCENT_GREEN, width=3), value=90),
        ),
        title=dict(text="Model Confidence", font=dict(size=14, color=DARK_MUTED)),
    ))
    fig.update_layout(
        paper_bgcolor=DARK_SURFACE,
        font=dict(color=DARK_TEXT),
        height=220,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# 9. RISK SCORE GAUGE
# ---------------------------------------------------------------------------

def plot_risk_gauge(risk_score: int, risk_level: str = "Low") -> go.Figure:
    """
    Risk level gauge (0–100) coloured by severity.

    Parameters
    ----------
    risk_score : int 0–100
    risk_level : 'Low' | 'Moderate' | 'High'
    """
    bar_color = {"Low": ACCENT_GREEN, "Moderate": ACCENT_AMBER, "High": ACCENT_RED}.get(
        risk_level, ACCENT_CYAN
    )
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        number=dict(font=dict(size=28, color=bar_color)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=DARK_MUTED,
                      tickfont=dict(color=DARK_MUTED)),
            bar=dict(color=bar_color, thickness=0.25),
            bgcolor="#0A0F1D",
            bordercolor="#1E293B",
            steps=[
                dict(range=[0,  34], color="#0a200a"),
                dict(range=[34, 69], color="#201a0a"),
                dict(range=[69, 100], color="#200a0a"),
            ],
        ),
        title=dict(text=f"Cardiac Risk Score ({risk_level})",
                   font=dict(size=14, color=DARK_MUTED)),
    ))
    fig.update_layout(
        paper_bgcolor=DARK_SURFACE,
        font=dict(color=DARK_TEXT),
        height=220,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# 10. PREDICTION TIMELINE
# ---------------------------------------------------------------------------

def plot_prediction_timeline(predictions: list) -> go.Figure:
    """
    Line + dot scatter of prediction confidence over historical entries.

    Parameters
    ----------
    predictions : list of prediction dicts (from database.get_all_predictions)
    """
    if not predictions:
        fig = go.Figure()
        fig.update_layout(**_dark_layout(
            title=dict(text="No predictions yet.", font=dict(size=13, color=DARK_MUTED)),
            height=200,
        ))
        return fig

    ids        = [p["id"] for p in predictions][::-1]
    confidences= [p["confidence"] for p in predictions][::-1]
    classes    = [p["predicted_class"] for p in predictions][::-1]
    colors     = [CLASS_COLORS.get(c, ACCENT_CYAN) for c in classes]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ids, y=confidences,
        mode="lines+markers",
        line=dict(color=ACCENT_CYAN, width=1.5),
        marker=dict(color=colors, size=10, line=dict(color="#070A13", width=1)),
        text=[CLASS_NAMES.get(c, c) for c in classes],
        hovertemplate="ID: %{x}<br>Confidence: %{y:.1f}%<br>%{text}<extra></extra>",
        name="Confidence",
    ))
    fig.update_layout(**_dark_layout(
        title=dict(text="Prediction History Timeline", font=dict(size=14, color="#FFFFFF")),
        xaxis=dict(title="Prediction ID", color=DARK_MUTED,
                   gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="Confidence (%)", range=[0, 105], color=DARK_MUTED,
                   gridcolor="rgba(255,255,255,0.05)"),
        height=300,
    ))
    return fig
