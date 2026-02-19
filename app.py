"""
Streamlit App — Prédiction du cours MSFT
LSTM vs Bidirectional LSTM
"""

import warnings
warnings.filterwarnings('ignore')

import os
import pickle
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import yfinance as yf
import ta

# ─── Configuration Streamlit ─────────────────────────────────────────────────
st.set_page_config(
    page_title="MSFT Stock Predictor — LSTM / BiLSTM",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS Custom ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d6a8f 100%);
        border-radius: 12px;
        padding: 16px 20px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        margin: 6px 0;
    }
    .metric-card h3 { margin: 0; font-size: 14px; opacity: 0.85; }
    .metric-card h2 { margin: 6px 0 0; font-size: 28px; font-weight: 800; }
    .best-badge {
        background: linear-gradient(135deg, #f5a623 0%, #f76b1c 100%);
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 13px;
        font-weight: 700;
        color: white;
    }
    .stAlert { border-radius: 10px; }
    div[data-testid="stMetricValue"] { font-size: 28px !important; }
</style>
""", unsafe_allow_html=True)

# ─── Chargement des modèles ────────────────────────────────────────────────
BUNDLE_DIR = "streamlit_bundle"
MODELS_DIR = "models"

@st.cache_resource(show_spinner="Chargement des modèles...")
def load_all_models():
    """Charge les modèles et scalers depuis le bundle ou models/."""
    import tensorflow as tf
    from tensorflow.keras.models import load_model

    dirs = [BUNDLE_DIR, MODELS_DIR, "export", "."]
    meta, scaler_X, scaler_y = None, None, None
    models = {}

    for d in dirs:
        if meta is None:
            for fname in ["meta.pkl"]:
                fpath = os.path.join(d, fname)
                if os.path.exists(fpath):
                    with open(fpath, 'rb') as f:
                        meta = pickle.load(f)
                    break

        if scaler_X is None:
            fpath = os.path.join(d, "scaler_X.pkl")
            if os.path.exists(fpath):
                with open(fpath, 'rb') as f:
                    scaler_X = pickle.load(f)

        if scaler_y is None:
            fpath = os.path.join(d, "scaler_y.pkl")
            if os.path.exists(fpath):
                with open(fpath, 'rb') as f:
                    scaler_y = pickle.load(f)

    # Chargement des modèles Keras
    model_files = {
        'LSTM'  : ['lstm_best.keras', 'lstm_model.keras', 'lstm_model.h5'],
        'BiLSTM': ['bilstm_best.keras', 'bilstm_model.keras', 'bilstm_model.h5'],
    }

    for name, fnames in model_files.items():
        for d in dirs:
            if name not in models:
                for fname in fnames:
                    fpath = os.path.join(d, fname)
                    if os.path.exists(fpath):
                        try:
                            models[name] = load_model(fpath, compile=False)
                            break
                        except Exception:
                            pass

    # Sélection best_model
    best = None
    selection_path = os.path.join(MODELS_DIR, "selection.json")
    if os.path.exists(selection_path):
        with open(selection_path) as f:
            sel = json.load(f)
        best = sel.get('best_model', 'BiLSTM')
    elif meta:
        best = meta.get('best_model', 'BiLSTM')
    else:
        best = 'BiLSTM'

    return models, scaler_X, scaler_y, meta, best


@st.cache_data(ttl=300, show_spinner="Téléchargement des données MSFT...")
def fetch_msft_data(period="2y"):
    """Télécharge les données MSFT récentes."""
    df = yf.download("MSFT", period=period, progress=False)
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df.sort_index(inplace=True)
    return df


def add_indicators(df):
    """Ajoute les indicateurs techniques."""
    if df is None or df.empty:
        return df
    # Avoid TA errors on tiny/empty downloads
    if len(df) < 20:
        return df.iloc[0:0].copy()

    df = df.copy()
    df['MA_7']   = df['Close'].rolling(7).mean()
    df['MA_21']  = df['Close'].rolling(21).mean()
    df['MA_50']  = df['Close'].rolling(50).mean()
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['RSI']    = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
    macd = ta.trend.MACD(df['Close'])
    df['MACD']        = macd.macd()
    df['MACD_signal'] = macd.macd_signal()
    df['MACD_hist']   = macd.macd_diff()
    bb = ta.volatility.BollingerBands(df['Close'], window=20)
    df['BB_upper'] = bb.bollinger_hband()
    df['BB_lower'] = bb.bollinger_lband()
    df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['Close']
    df['ATR']    = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Close']).average_true_range()
    df['OBV']    = ta.volume.OnBalanceVolumeIndicator(df['Close'], df['Volume']).on_balance_volume()
    df['Day_of_week'] = df.index.dayofweek
    df['Month']       = df.index.month
    df['Quarter']     = df.index.quarter
    df['Return_1d']   = df['Close'].pct_change(1)
    df['Return_5d']   = df['Close'].pct_change(5)
    df.dropna(inplace=True)
    return df


def prepare_sequence(df, features, scaler_X, seq_len):
    """Prépare la séquence d'entrée pour le modèle."""
    X = df[features].values
    X_scaled = scaler_X.transform(X)
    if len(X_scaled) < seq_len:
        return None
    return X_scaled[-seq_len:].reshape(1, seq_len, len(features))


def predict_next_n_days(model, last_sequence, scaler_X, scaler_y, features, n_days):
    """Prédiction itérative sur N jours futurs."""
    seq = last_sequence.copy()  # shape (1, seq_len, n_feat)
    preds = []

    for _ in range(n_days):
        pred_scaled = model.predict(seq, verbose=0)
        pred_real   = scaler_y.inverse_transform(pred_scaled)[0, 0]
        preds.append(pred_real)

        # Décaler la séquence (approximatif pour multi-step)
        new_step = seq[0, -1, :].copy()
        close_idx = features.index('Close') if 'Close' in features else 3
        new_step[close_idx] = scaler_X.transform(
            [[pred_real if i == close_idx else seq[0, -1, i]
              * (scaler_X.data_max_[i] - scaler_X.data_min_[i]) + scaler_X.data_min_[i]
              for i in range(len(features))]]
        )[0, close_idx]

        seq = np.concatenate([seq[:, 1:, :], new_step.reshape(1, 1, -1)], axis=1)

    return preds


# ─── Interface ────────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div style="text-align:center; padding:10px 0 20px;">
        <h1 style="font-size:2.4rem; font-weight:900; margin:0;">
            📈 Microsoft Stock Predictor
        </h1>
        <p style="color:#8899aa; font-size:1.1rem; margin:6px 0 0;">
            LSTM &amp; Bidirectional LSTM — Analyse &amp; Prédiction du cours MSFT
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Chargement
    try:
        models, scaler_X, scaler_y, meta, best_name = load_all_models()
    except Exception as e:
        st.error(f"❌ Erreur de chargement des modèles : {e}")
        st.info("Exécute d'abord les notebooks 1 → 4 pour entraîner et exporter les modèles.")
        st.stop()

    meta = meta or {}
    if not meta:
        st.warning("Aucun fichier meta.pkl détecté. Valeurs par défaut pour features et seq_len.")

    FEATURES = meta.get('features', [
        'Open','High','Low','Close','Volume',
        'MA_7','MA_21','MA_50','EMA_12','EMA_26',
        'RSI','MACD','MACD_signal','MACD_hist',
        'BB_upper','BB_lower','BB_width',
        'ATR','OBV',
        'Return_1d','Return_5d',
        'Day_of_week','Month','Quarter'
    ])
    SEQ_LEN = meta.get('seq_len', 60)

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/9/96/Microsoft_logo_%282012%29.svg",
                 width=120)
        st.markdown("---")
        st.markdown("### ⚙️ Configuration")

        model_choice = st.radio(
            "Modèle de prédiction",
            options=list(models.keys()) + ['Les deux'],
            index=list(models.keys()).index(best_name) if best_name in models else 0,
            help="Sélectionne le modèle pour les prédictions"
        )
        if best_name in models:
            st.markdown(f'<span class="best-badge">🏆 Recommandé : {best_name}</span>',
                        unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📅 Données")
        period = st.selectbox(
            "Historique",
            ["6mo", "1y", "2y", "3y", "5y"],
            index=2
        )
        n_forecast = st.slider(
            "Jours à prédire",
            min_value=1, max_value=30, value=7,
            help="Nombre de jours futurs à prédire"
        )

        st.markdown("---")
        st.markdown("### 📊 Affichage")
        show_indicators = st.multiselect(
            "Indicateurs techniques",
            ["MA_21", "MA_50", "BB_upper", "BB_lower", "RSI", "MACD", "Volume"],
            default=["MA_21", "MA_50"]
        )
        show_ci = st.checkbox("Afficher intervalle de confiance", value=True)

        st.markdown("---")
        st.caption(f"Modèles disponibles : {', '.join(models.keys())}")
        st.caption(f"Séquence : {SEQ_LEN} jours | Features : {len(FEATURES)}")

    # ── Données ───────────────────────────────────────────────────────────────
    with st.spinner("Téléchargement des données..."):
        df_raw = fetch_msft_data(period=period)
        df     = add_indicators(df_raw)

    if df.empty or len(df) < SEQ_LEN:
        st.error(f"Données insuffisantes ({len(df)} jours). Besoin d'au moins {SEQ_LEN} jours.")
        st.stop()

    # ── KPIs actuels ──────────────────────────────────────────────────────────
    last_price  = float(df['Close'].iloc[-1])
    prev_price  = float(df['Close'].iloc[-2])
    price_chg   = last_price - prev_price
    price_pct   = (price_chg / prev_price) * 100
    high_52w    = float(df['High'].rolling(252).max().iloc[-1])
    low_52w     = float(df['Low'].rolling(252).min().iloc[-1])
    last_rsi    = float(df['RSI'].iloc[-1])
    last_vol    = int(df['Volume'].iloc[-1])

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("💰 Prix actuel", f"${last_price:.2f}",
                f"{'+' if price_chg >= 0 else ''}{price_chg:.2f} ({price_pct:+.2f}%)")
    col2.metric("📈 52W High", f"${high_52w:.2f}")
    col3.metric("📉 52W Low",  f"${low_52w:.2f}")
    col4.metric("⚡ RSI (14)", f"{last_rsi:.1f}",
                "Surachat" if last_rsi > 70 else ("Survente" if last_rsi < 30 else "Neutre"))
    col5.metric("📊 Volume", f"{last_vol:,.0f}")

    st.markdown("---")

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab_pred, tab_chart, tab_compare, tab_info = st.tabs([
        "🔮 Prédictions", "📊 Graphiques", "⚖️ Comparaison Modèles", "ℹ️ Infos"
    ])

    # ────────────────────── TAB 1 : PRÉDICTIONS ──────────────────────────────
    with tab_pred:
        st.subheader("🔮 Prédictions de cours")

        # Préparer séquence
        selected_models = list(models.keys()) if model_choice == 'Les deux' else [model_choice]
        seq = prepare_sequence(df, FEATURES, scaler_X, SEQ_LEN)

        if seq is None:
            st.error("Données insuffisantes pour la séquence.")
            st.stop()

        all_predictions = {}
        for mname in selected_models:
            model = models[mname]
            preds = predict_next_n_days(
                model, seq, scaler_X, scaler_y, FEATURES, n_forecast
            )
            all_predictions[mname] = preds

        # Dates futures (jours ouvrables)
        last_date  = df.index[-1]
        future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n_forecast)

        # Graphique prédictions
        fig = go.Figure()

        # Historique (30 derniers jours)
        hist_days = 30
        df_hist   = df.tail(hist_days)
        fig.add_trace(go.Scatter(
            x=df_hist.index, y=df_hist['Close'],
            name='Historique', line=dict(color='#4fc3f7', width=2),
            mode='lines+markers', marker=dict(size=3)
        ))

        colors_map = {'LSTM': '#ff7043', 'BiLSTM': '#66bb6a'}

        for mname, preds in all_predictions.items():
            color = colors_map.get(mname, '#ab47bc')
            is_best = (mname == best_name)

            # Ligne de prédiction
            x_conn = [df_hist.index[-1]] + list(future_dates)
            y_conn = [last_price] + preds
            fig.add_trace(go.Scatter(
                x=x_conn, y=y_conn,
                name=f'{mname}{"  🏆" if is_best else ""}',
                line=dict(color=color, width=3 if is_best else 2,
                          dash='solid' if is_best else 'dash'),
                mode='lines+markers', marker=dict(size=6 if is_best else 4)
            ))

            # Intervalle de confiance (±5% simplifié)
            if show_ci:
                ci_upper = [p * 1.05 for p in preds]
                ci_lower = [p * 0.95 for p in preds]
                fig.add_trace(go.Scatter(
                    x=list(future_dates) + list(future_dates[::-1]),
                    y=ci_upper + ci_lower[::-1],
                    fill='toself', fillcolor=color,
                    opacity=0.08, line=dict(width=0),
                    name=f'{mname} CI (±5%)', showlegend=True
                ))

        fig.add_vline(x=last_date, line_dash="dash",
                      line_color="gray", opacity=0.6)
        fig.add_annotation(
            x=last_date, y=1, xref="x", yref="paper",
            text="Aujourd'hui", showarrow=False,
            xanchor="left", yanchor="top",
            font=dict(color="gray")
        )

        fig.update_layout(
            title=f"MSFT — Prédiction sur {n_forecast} jours",
            xaxis_title="Date",
            yaxis_title="Prix ($)",
            height=480,
            template="plotly_dark",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)

        # Tableau des prédictions
        st.markdown("### 📋 Détail des prédictions")
        pred_df_data = {'Date': [d.strftime('%Y-%m-%d') for d in future_dates]}
        pred_df_data['Réel actuel'] = [f"${last_price:.2f}"] + ['—'] * (n_forecast - 1)

        for mname, preds in all_predictions.items():
            pred_df_data[mname] = [f"${p:.2f}" for p in preds]
            changes = [(p - last_price) / last_price * 100 for p in preds]
            pred_df_data[f'{mname} Δ%'] = [f"{'+' if c >= 0 else ''}{c:.2f}%" for c in changes]

        st.dataframe(
            pd.DataFrame(pred_df_data).set_index('Date'),
            use_container_width=True
        )

        # Signal de trading
        st.markdown("### 📡 Signal de Trading")
        for mname, preds in all_predictions.items():
            final_pred  = preds[-1]
            price_delta = final_pred - last_price
            signal_pct  = (price_delta / last_price) * 100

            if signal_pct > 3:
                signal, emoji, color_sig = "ACHAT FORT", "🟢", "green"
            elif signal_pct > 0.5:
                signal, emoji, color_sig = "ACHAT", "🟡", "orange"
            elif signal_pct > -0.5:
                signal, emoji, color_sig = "NEUTRE", "⚪", "gray"
            elif signal_pct > -3:
                signal, emoji, color_sig = "VENTE", "🟠", "orange"
            else:
                signal, emoji, color_sig = "VENTE FORT", "🔴", "red"

            is_best_txt = " (🏆 Meilleur modèle)" if mname == best_name else ""
            st.markdown(f"""
            <div style="background:#1a2332; border-radius:10px; padding:14px 20px; margin:8px 0;
                        border-left: 4px solid {color_sig};">
                <strong>{mname}{is_best_txt}</strong><br>
                {emoji} Signal : <strong>{signal}</strong> &nbsp;|&nbsp;
                Prédiction J+{n_forecast} : <strong>${final_pred:.2f}</strong> &nbsp;|&nbsp;
                Variation : <strong>{'+' if signal_pct >= 0 else ''}{signal_pct:.2f}%</strong>
            </div>
            """, unsafe_allow_html=True)

    # ────────────────────── TAB 2 : GRAPHIQUES ────────────────────────────────
    with tab_chart:
        st.subheader("📊 Analyse Technique")

        # Graphique principal avec indicateurs
        rows = 1
        if "RSI" in show_indicators: rows += 1
        if "MACD" in show_indicators: rows += 1
        if "Volume" in show_indicators: rows += 1

        row_heights = [0.55] + [0.15] * (rows - 1)
        subplot_titles = ["Prix & Indicateurs"]
        if "RSI" in show_indicators: subplot_titles.append("RSI (14)")
        if "MACD" in show_indicators: subplot_titles.append("MACD")
        if "Volume" in show_indicators: subplot_titles.append("Volume")

        fig2 = make_subplots(
            rows=rows, cols=1, shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=row_heights,
            subplot_titles=subplot_titles
        )

        # Candlestick
        fig2.add_trace(go.Candlestick(
            x=df.index, open=df['Open'], high=df['High'],
            low=df['Low'], close=df['Close'],
            name='OHLC', increasing_line_color='#26a69a',
            decreasing_line_color='#ef5350'
        ), row=1, col=1)

        # Indicateurs sur le prix
        ind_colors = {
            'MA_21': '#ffcc02', 'MA_50': '#ff6b6b',
            'BB_upper': '#80cbc4', 'BB_lower': '#80cbc4'
        }
        for ind in ['MA_21', 'MA_50', 'BB_upper', 'BB_lower']:
            if ind in show_indicators and ind in df.columns:
                dash = 'dot' if 'BB' in ind else 'solid'
                fig2.add_trace(go.Scatter(
                    x=df.index, y=df[ind],
                    name=ind, line=dict(color=ind_colors.get(ind, 'white'), width=1, dash=dash)
                ), row=1, col=1)

        if 'BB_upper' in show_indicators and 'BB_lower' in show_indicators:
            fig2.add_trace(go.Scatter(
                x=list(df.index) + list(df.index[::-1]),
                y=list(df['BB_upper']) + list(df['BB_lower'][::-1]),
                fill='toself', fillcolor='rgba(128,203,196,0.08)',
                line=dict(width=0), name='BB Zone', showlegend=False
            ), row=1, col=1)

        cur_row = 2
        if "RSI" in show_indicators:
            fig2.add_trace(go.Scatter(
                x=df.index, y=df['RSI'], name='RSI',
                line=dict(color='#ab47bc', width=1.5)
            ), row=cur_row, col=1)
            fig2.add_hline(y=70, line_dash="dash", line_color="red",   opacity=0.6, row=cur_row, col=1)
            fig2.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.6, row=cur_row, col=1)
            cur_row += 1

        if "MACD" in show_indicators:
            fig2.add_trace(go.Scatter(
                x=df.index, y=df['MACD'], name='MACD', line=dict(color='#42a5f5')
            ), row=cur_row, col=1)
            fig2.add_trace(go.Scatter(
                x=df.index, y=df['MACD_signal'], name='Signal', line=dict(color='#ff7043', dash='dash')
            ), row=cur_row, col=1)
            fig2.add_trace(go.Bar(
                x=df.index, y=df['MACD_hist'], name='Histogram',
                marker_color=['#26a69a' if v >= 0 else '#ef5350' for v in df['MACD_hist']]
            ), row=cur_row, col=1)
            cur_row += 1

        if "Volume" in show_indicators:
            colors_vol = ['#26a69a' if df['Close'].iloc[i] >= df['Open'].iloc[i]
                          else '#ef5350' for i in range(len(df))]
            fig2.add_trace(go.Bar(
                x=df.index, y=df['Volume'], name='Volume', marker_color=colors_vol
            ), row=cur_row, col=1)

        fig2.update_layout(
            height=200 * rows + 200,
            template="plotly_dark",
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
            xaxis_rangeslider_visible=False,
            hovermode="x unified"
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ────────────────────── TAB 3 : COMPARAISON ───────────────────────────────
    with tab_compare:
        st.subheader("⚖️ Comparaison LSTM vs BiLSTM")

        sel_path = os.path.join(MODELS_DIR, "selection.json")
        if os.path.exists(sel_path):
            with open(sel_path) as f:
                sel = json.load(f)

            metrics_data = {
                'LSTM'  : sel.get('metrics_lstm',   {}),
                'BiLSTM': sel.get('metrics_bilstm', {})
            }

            # Tableau métriques
            df_m = pd.DataFrame(metrics_data).T
            df_m.drop(columns=['Model'], errors='ignore', inplace=True)

            def style_metrics(df):
                def highlight(s):
                    lower_better = s.name in ['MAE ($)', 'RMSE ($)', 'MAPE (%)']
                    best_idx = s.idxmin() if lower_better else s.idxmax()
                    return ['background-color: #1b5e20; color: white; font-weight: bold'
                            if i == best_idx else '' for i in s.index]
                return df.style.apply(highlight).format('{:.4f}')

            st.markdown("#### Métriques sur le jeu de test")
            st.dataframe(style_metrics(df_m.astype(float)), use_container_width=True)

            # Radar chart
            metric_keys = ['MAE ($)', 'RMSE ($)', 'MAPE (%)', 'R²', 'Dir. Acc (%)']
            available   = [k for k in metric_keys if k in df_m.columns]

            if available:
                norm_vals = {}
                for mname in df_m.index:
                    norm_row = []
                    for k in available:
                        v    = float(df_m.loc[mname, k])
                        vmin = float(df_m[k].min())
                        vmax = float(df_m[k].max())
                        if k in ['MAE ($)', 'RMSE ($)', 'MAPE (%)']:
                            norm = 1 - (v - vmin) / (vmax - vmin + 1e-9)
                        else:
                            norm = (v - vmin) / (vmax - vmin + 1e-9)
                        norm_row.append(norm)
                    norm_vals[mname] = norm_row

                fig_radar = go.Figure()
                r_colors  = {'LSTM': '#ff7043', 'BiLSTM': '#66bb6a'}
                for mname, vals in norm_vals.items():
                    fig_radar.add_trace(go.Scatterpolar(
                        r=vals + [vals[0]], theta=available + [available[0]],
                        fill='toself', name=mname,
                        line=dict(color=r_colors.get(mname, 'white'), width=2),
                        opacity=0.7
                    ))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    template="plotly_dark",
                    title="Profil de performance normalisé (plus = meilleur)",
                    height=450,
                    showlegend=True
                )
                st.plotly_chart(fig_radar, use_container_width=True)

            # Bar charts métriques
            fig_bar = make_subplots(rows=1, cols=len(available), subplot_titles=available)
            for col_idx, metric in enumerate(available, 1):
                for mname, color in [('LSTM', '#ff7043'), ('BiLSTM', '#66bb6a')]:
                    if mname in df_m.index:
                        fig_bar.add_trace(
                            go.Bar(x=[mname], y=[float(df_m.loc[mname, metric])],
                                   name=mname, marker_color=color,
                                   showlegend=(col_idx == 1)),
                            row=1, col=col_idx
                        )
            fig_bar.update_layout(
                height=350, template="plotly_dark", barmode='group',
                title="Comparaison par métrique"
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            # Résumé
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1b3a1b 0%, #2e7d32 100%);
                        border-radius: 12px; padding: 20px 24px; margin-top: 10px;">
                <h3 style="margin:0; color:#a5d6a7;">🏆 Verdict</h3>
                <p style="margin:10px 0 0; font-size:1.1rem;">
                    Le modèle <strong style="color:#69f0ae; font-size:1.3rem;">{best_name}</strong>
                    est sélectionné comme meilleur modèle basé sur un score composite
                    pondérant MAE, RMSE, MAPE, R² et la précision directionnelle.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Lance le notebook 3_evaluate.ipynb pour générer les métriques de comparaison.")

        # Courbes d'apprentissage
        st.markdown("#### Courbes d'apprentissage")
        histories = {}
        for mname in ['lstm', 'bilstm']:
            hpath = os.path.join(MODELS_DIR, f"{mname}_history.json")
            if os.path.exists(hpath):
                with open(hpath) as f:
                    histories[mname.upper() if mname != 'bilstm' else 'BiLSTM'] = json.load(f)

        if histories:
            fig_lc = make_subplots(rows=1, cols=2,
                                   subplot_titles=["Training Loss", "Validation Loss"])
            lc_colors = {'LSTM': '#ff7043', 'BiLSTM': '#66bb6a'}
            for mname, h in histories.items():
                color = lc_colors.get(mname, 'white')
                if 'loss' in h:
                    fig_lc.add_trace(go.Scatter(
                        y=h['loss'], name=f'{mname} Train',
                        line=dict(color=color, width=1.5)
                    ), row=1, col=1)
                if 'val_loss' in h:
                    fig_lc.add_trace(go.Scatter(
                        y=h['val_loss'], name=f'{mname} Val',
                        line=dict(color=color, width=1.5, dash='dash')
                    ), row=1, col=2)
            fig_lc.update_layout(height=350, template="plotly_dark")
            st.plotly_chart(fig_lc, use_container_width=True)
        else:
            st.info("Historiques d'entraînement non disponibles.")

    # ────────────────────── TAB 4 : INFOS ────────────────────────────────────
    with tab_info:
        st.subheader("ℹ️ Informations sur les modèles")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("### Architecture LSTM")
            st.markdown("""
            ```
            Input (seq_len=60, n_features=24)
                ↓
            LSTM(128, return_sequences=True)
            + BatchNormalization
            + Dropout(0.3)
                ↓
            LSTM(64, return_sequences=False)
            + BatchNormalization
            + Dropout(0.3)
                ↓
            Dense(32, relu)
            + Dropout(0.15)
                ↓
            Dense(1, linear)  →  Prix prédit
            ```
            **Paramètres :** ~250K
            """)

        with col_b:
            st.markdown("### Architecture BiLSTM")
            st.markdown("""
            ```
            Input (seq_len=60, n_features=24)
                ↓
            Bidirectional(LSTM(128)) → 256 units
            + BatchNormalization
            + Dropout(0.3)
                ↓
            Bidirectional(LSTM(64))  → 128 units
            + BatchNormalization
            + Dropout(0.3)
                ↓
            Dense(32, relu)
            + Dropout(0.15)
                ↓
            Dense(1, linear)  →  Prix prédit
            ```
            **Paramètres :** ~500K (2× contexte)
            """)

        st.markdown("---")
        st.markdown("### 🔧 Configuration d'entraînement")
        st.markdown("""
        | Paramètre | Valeur |
        |-----------|--------|
        | Loss | Huber Loss |
        | Optimizer | Adam (lr=1e-3) |
        | Batch Size | 32 |
        | Epochs max | 150 |
        | Early Stopping | patience=20 |
        | LR Scheduler | ReduceLR (factor=0.5, patience=10) |
        | Régularisation | L2=1e-4 |
        | Split | 70% Train / 15% Val / 15% Test |
        """)

        st.markdown("### 📐 Features utilisées (24)")
        feat_cats = {
            "Prix OHLCV (5)": ["Open", "High", "Low", "Close", "Volume"],
            "Moyennes mobiles (5)": ["MA_7", "MA_21", "MA_50", "EMA_12", "EMA_26"],
            "Momentum (4)": ["RSI", "MACD", "MACD_signal", "MACD_hist"],
            "Volatilité (4)": ["BB_upper", "BB_lower", "BB_width", "ATR"],
            "Volume (1)": ["OBV"],
            "Rendements (2)": ["Return_1d", "Return_5d"],
            "Temps (3)": ["Day_of_week", "Month", "Quarter"],
        }
        for cat, feats in feat_cats.items():
            st.markdown(f"**{cat}** : `{'` · `'.join(feats)}`")

        # Métadonnées modèle
        if meta:
            st.markdown("---")
            st.markdown("### 📁 Métadonnées")
            meta_display = {k: str(v) for k, v in meta.items()
                            if k not in ['features']}
            st.json(meta_display)

    # Footer
    st.markdown("---")
    st.caption(
        f"📅 Dernière mise à jour des données : {df.index[-1].strftime('%Y-%m-%d')}  |  "
        f"🏆 Meilleur modèle : **{best_name}**  |  "
        f"⚡ Propulsé par TensorFlow & Streamlit"
    )


if __name__ == "__main__":
    main()
