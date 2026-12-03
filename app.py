"""FreshVision AI — AI-Based Food Freshness Estimation Using Image Feature Learning."""

from __future__ import annotations

import html

import streamlit as st

st.set_page_config(
    page_title="FreshVision AI — Food Freshness Detection",
    page_icon="🍎",
    layout="wide",
)

try:
    from model_utils import (
        MODEL_PATH,
        get_device,
        load_trained_model,
        predict_image,
        validate_and_load_image,
    )

    DEPS_AVAILABLE = True
except ModuleNotFoundError as exc:
    DEPS_AVAILABLE = False
    MISSING_DEP_ERROR = str(exc)

try:
    from db_utils import (
        fetch_prediction_analytics,
        fetch_prediction_history,
        save_prediction_record,
    )

    DB_MODULE_AVAILABLE = True
except ModuleNotFoundError:
    DB_MODULE_AVAILABLE = False

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit


@st.cache_resource
def get_model():
    """Load and cache the trained MobileNetV2 model."""
    return load_trained_model(MODEL_PATH, device=get_device())


def init_session_state() -> None:
    """Initialize UI state keys once per session."""
    defaults = {
        "nav_page": "Home",
        "uploader_key": 0,
        "last_result": None,
        "last_file_sig": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_upload() -> None:
    """Clear the current uploaded image and prediction result."""
    st.session_state.uploader_key += 1
    st.session_state.last_result = None
    st.session_state.last_file_sig = None


def inject_subtle_styles() -> None:
    """Add subtle SaaS card elevation, smooth fade-in, and pill accents."""
    st.html(
        """
        <style>
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .st-key-upload_card, .st-key-result_card, .st-key-step_1, .st-key-step_2, .st-key-step_3, .st-key-about_card, .st-key-history_card, .st-key-analytics_card, .st-key-recent_stats_card {
            background-color: #FFFFFF;
            box-shadow: 0 10px 30px rgba(31, 41, 55, 0.06);
            border-radius: 20px;
            animation: fadeUp 0.35s ease-out;
        }
        .fv-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 12px 0 18px 0;
        }
        .fv-pill {
            background: #EEF6EE;
            color: #1B5E20;
            border: 1px solid #C8E6C9;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.88rem;
            font-weight: 500;
        }
        .fv-bar-track {
            width: 100%;
            height: 14px;
            background: #F1F5F9;
            border-radius: 999px;
            overflow: hidden;
            margin: 8px 0 12px 0;
        }
        .fv-bar-fill-fresh {
            height: 100%;
            background: linear-gradient(90deg, #43A047, #2E7D32);
            border-radius: 999px;
            transition: width 0.5s ease;
        }
        .fv-bar-fill-rotten {
            height: 100%;
            background: linear-gradient(90deg, #E53935, #C62828);
            border-radius: 999px;
            transition: width 0.5s ease;
        }
        .fv-footer {
            margin-top: 2.5rem;
            padding: 1.5rem 0 0.5rem 0;
            border-top: 1px solid #E5E7EB;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            color: #4B5563;
            font-size: 0.9rem;
        }
        </style>
        """
    )


def render_navigation() -> str:
    """Render the top navigation bar and return the active section."""
    nav_row = st.container(
        horizontal=True,
        vertical_alignment="center",
        horizontal_alignment="distribute",
    )
    with nav_row:
        brand_col = st.container(horizontal=True, vertical_alignment="center")
        with brand_col:
            st.markdown("### 🍎 FreshVision AI")
            st.caption("AI-Based Food Freshness Estimation")

        controls_col = st.container(horizontal=True, vertical_alignment="center")
        with controls_col:
            selected = st.segmented_control(
                "Navigation",
                options=["Home", "Analytics", "How It Works", "About"],
                default=st.session_state.nav_page,
                key="nav_control",
                label_visibility="collapsed",
            )
            if selected and selected != st.session_state.nav_page:
                st.session_state.nav_page = selected
                st.rerun()

            if st.button("Check Freshness", type="primary", icon=":material/eco:"):
                st.session_state.nav_page = "Home"
                st.rerun()

    return st.session_state.nav_page


def render_how_it_works() -> None:
    """Render the 3-step How It Works section."""
    st.space("medium")
    st.subheader("How it works", icon=":material/auto_awesome:")
    st.caption(
        "Three simple steps from produce photo to real-time MobileNetV2 freshness estimation."
    )

    col1, col2, col3 = st.columns(3, gap="medium")
    steps = [
        (
            col1,
            "step_1",
            ":material/cloud_upload:",
            "Step 1 · Upload a food image",
            "Drag and drop or browse a fruit or vegetable photo in JPG, PNG, WEBP, or BMP format.",
        ),
        (
            col2,
            "step_2",
            ":material/psychology:",
            "Step 2 · AI analyzes image features",
            "Our trained MobileNetV2 deep learning model extracts visual cues such as color, texture, and surface blemishes.",
        ),
        (
            col3,
            "step_3",
            ":material/verified:",
            "Step 3 · View freshness prediction",
            "See whether the produce is Fresh or Rotten along with the real confidence percentage.",
        ),
    ]

    for col, key, icon, title, desc in steps:
        with col:
            with st.container(border=True, height="stretch", key=key):
                st.markdown(f"#### {icon} {title}")
                st.write(desc)


def render_about() -> None:
    """Render the About section with project and model details."""
    st.space("medium")
    with st.container(border=True, key="about_card"):
        st.subheader(
            "About FreshVision AI",
            icon=":material/science:",
        )
        st.markdown(
            "**Project Title:** AI-Based Food Freshness Estimation Using Image Feature Learning"
        )
        st.write(
            "FreshVision AI is an intelligent produce inspection system built with PyTorch, "
            "Torchvision (MobileNetV2 transfer learning), and Streamlit. It helps reduce food waste "
            "and support quality screening by classifying fruit and vegetable images as Fresh or Rotten."
        )
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Model architecture", "MobileNetV2")
        with col_b:
            st.metric("Target classes", "Fresh / Rotten")
        with col_c:
            st.metric("Input resolution", "224 × 224 RGB")


def render_result_card(image, filename: str, result: dict) -> None:
    """Render the prediction result card beside the uploaded image."""
    label = result["label"]
    confidence = result["confidence"]
    probabilities = result["probabilities"]
    is_fresh = label.lower() == "fresh"
    display_label = label.capitalize()

    st.space("medium")
    with st.container(border=True, key="result_card"):
        st.subheader("Prediction results", icon=":material/analytics:")
        img_col, info_col = st.columns([1, 1.35], gap="large", vertical_alignment="center")

        with img_col:
            st.image(
                image,
                caption=f"Analyzed: {filename}",
                alt=f"Uploaded produce image classified as {display_label}",
                width="stretch",
            )

        with info_col:
            if is_fresh:
                st.success(
                    f"Model Prediction: **{display_label}**",
                    icon=":material/check_circle:",
                )
                st.badge("Fresh", icon=":material/eco:", color="green")
            else:
                st.error(
                    f"Model Prediction: **{display_label}**",
                    icon=":material/warning:",
                )
                st.badge("Rotten", icon=":material/report:", color="red")

            st.metric("Confidence score", f"{confidence:.2%}")

            pct = max(0.0, min(confidence * 100.0, 100.0))
            bar_class = "fv-bar-fill-fresh" if is_fresh else "fv-bar-fill-rotten"
            st.html(
                f"""
                <div class="fv-bar-track" role="progressbar" aria-valuenow="{pct:.1f}" aria-valuemin="0" aria-valuemax="100">
                    <div class="{bar_class}" style="width: {pct:.1f}%;"></div>
                </div>
                """
            )

            st.caption("Class probabilities")
            prob_cols = st.columns(len(probabilities))
            for idx, (cls_name, prob) in enumerate(probabilities.items()):
                with prob_cols[idx]:
                    st.metric(cls_name.capitalize(), f"{prob:.2%}")

            db_saved = result.get("db_saved")
            db_message = result.get("db_message")
            if db_saved is True:
                st.caption(f":material/cloud_done: {db_message}")
            elif db_saved is False and db_message:
                st.caption(
                    f":material/cloud_off: Prediction completed, but MongoDB history was not saved ({db_message})."
                )


def render_home(model_ready: bool) -> None:
    """Render the Hero, Image Upload & Scanner card, Prediction Results, and How It Works."""
    st.space("small")
    hero_col, upload_col = st.columns([1.05, 1.15], gap="large", vertical_alignment="top")

    with hero_col:
        st.badge("AI-Powered Produce Inspection", icon=":material/eco:", color="green")
        st.title("Know Your Food. Keep It Fresh.")
        st.write(
            "AI-Based Food Freshness Estimation Using Image Feature Learning. "
            "Upload a photo of your fruit or vegetable to instantly classify whether it is "
            "**Fresh** or **Rotten** using deep visual feature extraction."
        )
        st.html(
            """
            <div class="fv-pill-row">
                <span class="fv-pill">🍎 Apple</span>
                <span class="fv-pill">🍌 Banana</span>
                <span class="fv-pill">🍇 Grape</span>
                <span class="fv-pill">🥭 Guava</span>
                <span class="fv-pill">🍊 Orange</span>
                <span class="fv-pill">🍓 Strawberry</span>
            </div>
            """
        )
        st.caption(
            "Powered by PyTorch MobileNetV2 trained on 3,200 labeled fruit images."
        )

    validated_image = None
    uploaded_name = None

    with upload_col:
        with st.container(border=True, key="upload_card"):
            header_row = st.container(
                horizontal=True,
                vertical_alignment="center",
                horizontal_alignment="distribute",
            )
            with header_row:
                st.subheader("Scan produce", icon=":material/photo_camera:")
                if model_ready:
                    st.badge("Model Ready", icon=":material/check_circle:", color="green")
                else:
                    st.badge("Model Missing", icon=":material/warning:", color="orange")

            if not model_ready:
                st.warning(
                    f"Trained model not found at `{MODEL_PATH}`. "
                    "Run `python train.py` to generate the model checkpoint before analyzing.",
                    title="Model checkpoint required",
                )

            uploaded_file = st.file_uploader(
                "Drag and drop a fruit or vegetable image here",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                key=f"uploader_{st.session_state.uploader_key}",
                help="Supported formats: JPG, JPEG, PNG, WEBP, BMP",
            )

            if uploaded_file is not None:
                file_sig = (uploaded_file.name, uploaded_file.size)
                if st.session_state.last_file_sig != file_sig:
                    st.session_state.last_file_sig = file_sig
                    st.session_state.last_result = None

                if uploaded_file.size > MAX_UPLOAD_BYTES:
                    st.error(
                        f"File is too large ({uploaded_file.size / (1024 * 1024):.1f} MB). "
                        "Please upload an image smaller than 10 MB.",
                        title="File size limit exceeded",
                    )
                    st.session_state.last_result = None
                    validated_image = None
                else:
                    try:
                        validated_image = validate_and_load_image(uploaded_file)
                        uploaded_name = uploaded_file.name
                    except ValueError as exc:
                        st.error(str(exc), title="Invalid image file")
                        st.session_state.last_result = None
                        validated_image = None

                if validated_image is not None:
                    st.image(
                        validated_image,
                        caption=f"Selected: {uploaded_name}",
                        alt="Preview of uploaded fruit or vegetable image",
                        width="stretch",
                    )

                    action_row = st.container(horizontal=True, gap="small")
                    with action_row:
                        st.button(
                            "Change image",
                            icon=":material/swap_horiz:",
                            width="stretch",
                            on_click=reset_upload,
                        )
                        st.button(
                            "Remove image",
                            icon=":material/delete:",
                            width="stretch",
                            on_click=reset_upload,
                        )

                    analyze_clicked = st.button(
                        "Analyze Freshness",
                        type="primary",
                        icon=":material/biotech:",
                        width="stretch",
                        disabled=not model_ready,
                    )

                    if analyze_clicked and model_ready:
                        with st.spinner("Analyzing image features with MobileNetV2..."):
                            try:
                                model, class_names = get_model()
                                label, confidence, probabilities = predict_image(
                                    model,
                                    validated_image,
                                    class_names,
                                    device=get_device(),
                                )
                                db_saved = None
                                db_message = None
                                if DB_MODULE_AVAILABLE:
                                    raw_bytes = uploaded_file.getvalue()
                                    img_fmt = (
                                        uploaded_name.rsplit(".", 1)[-1].upper()
                                        if uploaded_name and "." in uploaded_name
                                        else "JPEG"
                                    )
                                    db_saved, db_message = save_prediction_record(
                                        filename=uploaded_name or "uploaded_image.jpg",
                                        image_bytes=raw_bytes,
                                        image_format=img_fmt,
                                        prediction=label,
                                        confidence=confidence,
                                        probabilities=probabilities,
                                    )

                                st.session_state.last_result = {
                                    "label": label,
                                    "confidence": confidence,
                                    "probabilities": probabilities,
                                    "db_saved": db_saved,
                                    "db_message": db_message,
                                }
                            except Exception as exc:
                                st.error(
                                    f"Could not run prediction: {exc}",
                                    title="Prediction error",
                                )

    if validated_image is not None and st.session_state.last_result is not None:
        render_result_card(validated_image, uploaded_name or "uploaded_image", st.session_state.last_result)

    render_how_it_works()
    render_prediction_history()


def render_prediction_history() -> None:
    """Render recent prediction history retrieved from MongoDB Atlas."""
    st.space("medium")
    with st.container(border=True, key="history_card"):
        header_row = st.container(
            horizontal=True,
            vertical_alignment="center",
            horizontal_alignment="distribute",
        )
        with header_row:
            st.subheader("Prediction history", icon=":material/history:")
            st.button(
                "Refresh history",
                icon=":material/refresh:",
                key="refresh_history_btn",
            )

        if not DB_MODULE_AVAILABLE:
            st.info(
                "MongoDB integration packages (`pymongo`, `python-dotenv`) are not installed.",
                title="Database unavailable",
            )
            return

        rows, db_err = fetch_prediction_history(limit=20)
        if db_err:
            st.warning(
                f"Could not load prediction history from MongoDB Atlas ({db_err}). "
                "Local freshness predictions still work normally.",
                title="MongoDB temporarily unavailable",
            )
            return

        if not rows:
            st.caption("No predictions saved to MongoDB Atlas yet. Analyze an image above to record history.")
            return

        columns = [
            "Filename",
            "Prediction",
            "Confidence (%)",
            "Fruit Class",
            "GridFS ID",
            "Timestamp",
        ]
        header_html = "".join(
            f"<th style='text-align:left;padding:10px 12px;border-bottom:2px solid #E5E7EB;color:#1F2937;font-size:0.85rem;font-weight:600;white-space:nowrap;'>{html.escape(col)}</th>"
            for col in columns
        )

        body_rows: list[str] = []
        for row in rows:
            pred_raw = str(row.get("Prediction", ""))
            pred_esc = html.escape(pred_raw)
            is_fresh = pred_raw.lower() == "fresh"
            badge_bg = "#EEF6EE" if is_fresh else "#FDECEC"
            badge_fg = "#1B5E20" if is_fresh else "#B71C1C"
            badge_html = (
                f"<span style='display:inline-block;padding:2px 10px;border-radius:999px;"
                f"background:{badge_bg};color:{badge_fg};font-weight:600;font-size:0.82rem;'>"
                f"{pred_esc}</span>"
            )

            conf_val = row.get("Confidence (%)", 0.0)
            conf_str = html.escape(
                f"{float(conf_val):.2f}%" if isinstance(conf_val, (int, float)) else str(conf_val)
            )
            filename_esc = html.escape(str(row.get("Filename", "")))
            fruit_esc = html.escape(str(row.get("Fruit Class", "")))
            gridfs_esc = html.escape(str(row.get("GridFS ID", "")))
            ts_esc = html.escape(str(row.get("Timestamp", "")))

            cell_style = "padding:10px 12px;border-bottom:1px solid #F1F5F9;color:#1F2937;font-size:0.88rem;white-space:nowrap;"
            body_rows.append(
                "<tr>"
                f"<td style='{cell_style}'>{filename_esc}</td>"
                f"<td style='{cell_style}'>{badge_html}</td>"
                f"<td style='{cell_style}'>{conf_str}</td>"
                f"<td style='{cell_style}'>{fruit_esc}</td>"
                f"<td style='{cell_style}font-family:monospace;font-size:0.8rem;color:#4B5563;'>{gridfs_esc}</td>"
                f"<td style='{cell_style}color:#4B5563;'>{ts_esc}</td>"
                "</tr>"
            )

        table_html = (
            "<div style='overflow-x:auto;border:1px solid #E5E7EB;border-radius:12px;background:#FFFFFF;'>"
            "<table style='width:100%;border-collapse:collapse;'>"
            f"<thead style='background:#FBFBF7;'><tr>{header_html}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            "</table>"
            "</div>"
        )
        st.markdown(table_html, unsafe_allow_html=True)


def render_analytics_dashboard() -> None:
    """Render the MongoDB-backed Analytics Dashboard for Fresh vs Rotten predictions."""
    st.space("small")
    with st.container(border=True, key="analytics_card"):
        header_row = st.container(
            horizontal=True,
            vertical_alignment="center",
            horizontal_alignment="distribute",
        )
        with header_row:
            st.subheader("Analytics dashboard", icon=":material/bar_chart:")
            st.button(
                "Refresh analytics",
                icon=":material/refresh:",
                key="refresh_analytics_btn",
            )

        st.caption(
            "Live statistics aggregated from MongoDB Atlas (`prediction_history`)."
        )

        if not DB_MODULE_AVAILABLE:
            st.info(
                "MongoDB integration packages (`pymongo`, `python-dotenv`) are not installed.",
                title="Database unavailable",
            )
            return

        stats, db_err = fetch_prediction_analytics(recent_limit=10)
        if db_err:
            st.warning(
                f"Could not load analytics from MongoDB Atlas ({db_err}). "
                "Local freshness predictions still work normally.",
                title="MongoDB temporarily unavailable",
            )
            return

        total = stats["total_count"]
        if total == 0:
            st.info(
                "No predictions have been recorded in MongoDB yet. "
                "Analyze a fruit or vegetable image on the Home page to populate analytics.",
                title="No prediction history yet",
            )
            return

        fresh_count = stats["fresh_count"]
        rotten_count = stats["rotten_count"]
        fresh_pct = (fresh_count / total) * 100.0
        rotten_pct = (rotten_count / total) * 100.0

        kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4, gap="medium")
        with kpi_1:
            st.metric("Total images analysed", f"{total}")
        with kpi_2:
            st.metric("Fresh predictions", f"{fresh_count}", delta=f"{fresh_pct:.1f}%")
        with kpi_3:
            st.metric("Rotten predictions", f"{rotten_count}", delta=f"{rotten_pct:.1f}%", delta_color="inverse")
        with kpi_4:
            st.metric("Average confidence", f"{stats['avg_confidence']:.2f}%")

        st.space("small")
        chart_col1, chart_col2 = st.columns(2, gap="large")

        with chart_col1:
            st.markdown("**Fresh vs Rotten distribution**")
            donut_option = {
                "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
                "legend": {"bottom": 0},
                "series": [
                    {
                        "name": "Freshness",
                        "type": "pie",
                        "radius": ["45%", "72%"],
                        "avoidLabelOverlap": True,
                        "itemStyle": {"borderRadius": 8, "borderColor": "#FFFFFF", "borderWidth": 2},
                        "label": {"show": True, "formatter": "{b}: {d}%"},
                        "data": [
                            {"value": fresh_count, "name": "Fresh", "itemStyle": {"color": "#2E7D32"}},
                            {"value": rotten_count, "name": "Rotten", "itemStyle": {"color": "#C62828"}},
                        ],
                    }
                ],
            }
            st.echarts_chart(
                donut_option,
                height=320,
                alt=f"Donut chart showing {fresh_count} Fresh and {rotten_count} Rotten predictions",
            )

        with chart_col2:
            st.markdown("**Prediction counts by class**")
            bar_option = {
                "tooltip": {"trigger": "axis"},
                "xAxis": {"type": "category", "data": ["Fresh", "Rotten"]},
                "yAxis": {"type": "value", "minInterval": 1},
                "series": [
                    {
                        "name": "Images",
                        "type": "bar",
                        "barWidth": "45%",
                        "data": [
                            {"value": fresh_count, "itemStyle": {"color": "#2E7D32", "borderRadius": [8, 8, 0, 0]}},
                            {"value": rotten_count, "itemStyle": {"color": "#C62828", "borderRadius": [8, 8, 0, 0]}},
                        ],
                    }
                ],
            }
            st.echarts_chart(
                bar_option,
                height=320,
                alt=f"Bar chart comparing {fresh_count} Fresh versus {rotten_count} Rotten predictions",
            )

    st.space("medium")
    with st.container(border=True, key="recent_stats_card"):
        st.subheader("Recent prediction statistics", icon=":material/schedule:")
        recent_records = stats["recent_records"]
        r_col1, r_col2, r_col3 = st.columns(3, gap="medium")
        with r_col1:
            st.metric("Recent scans shown", f"{len(recent_records)}")
        with r_col2:
            st.metric("Recent avg confidence", f"{stats['recent_avg_confidence']:.2f}%")
        with r_col3:
            st.metric("Latest prediction", stats["latest_timestamp"] or "N/A")

        st.space("small")
        for idx, rec in enumerate(recent_records):
            pred = rec["Prediction"]
            badge_color = "green" if pred.lower() == "fresh" else "red"
            row = st.container(
                horizontal=True,
                vertical_alignment="center",
                horizontal_alignment="distribute",
                key=f"recent_row_{idx}",
            )
            with row:
                st.write(f"**{rec['Filename']}**")
                st.badge(pred, color=badge_color)
                st.write(f"{rec['Confidence (%)']:.2f}%")
                st.caption(rec["Timestamp"])


def render_footer() -> None:
    """Render the FreshVision AI footer."""
    st.html(
        """
        <div class="fv-footer">
            <div>
                <strong>🍎 FreshVision AI</strong> — AI-Based Food Freshness Estimation Using Image Feature Learning
            </div>
            <div>
                © 2026 FreshVision AI. All rights reserved.
            </div>
        </div>
        """
    )


init_session_state()
inject_subtle_styles()
active_page = render_navigation()

if not DEPS_AVAILABLE:
    st.error(
        f"Missing required Python package ({MISSING_DEP_ERROR}). "
        "Please install dependencies first: `pip install -r requirements.txt`",
        title="Missing dependencies",
    )
    render_footer()
    st.stop()

is_model_ready = MODEL_PATH.is_file()

if active_page == "Home":
    render_home(is_model_ready)
elif active_page == "Analytics":
    render_analytics_dashboard()
    st.space("small")
    if st.button("Go to Freshness Scanner", type="primary", icon=":material/photo_camera:"):
        st.session_state.nav_page = "Home"
        st.rerun()
elif active_page == "How It Works":
    render_how_it_works()
    st.space("small")
    if st.button("Go to Freshness Scanner", type="primary", icon=":material/photo_camera:"):
        st.session_state.nav_page = "Home"
        st.rerun()
elif active_page == "About":
    render_about()
    st.space("small")
    if st.button("Go to Freshness Scanner", type="primary", icon=":material/photo_camera:"):
        st.session_state.nav_page = "Home"
        st.rerun()

render_footer()
