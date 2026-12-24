
import pandas as pd
import plotly.express as px
import streamlit as st
from fpdf import FPDF
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

import core

st.set_page_config(page_title="Banking Risk Intelligence", layout="wide")


@st.cache_data
def get_data():
    """Load the standardized UCI South German Credit dataset."""
    return core.load()


@st.cache_resource
def get_models(df):
    return core.train(df)


st.sidebar.title("Banking Risk Intelligence")
page = st.sidebar.radio(
    "Page",
    [
        "Executive overview",
        "Credit risk analysis",
        "Portfolio intelligence",
        "Customer 360",
        "Model performance",
        "Risk reports",
    ],
)

try:
    df, source = get_data()
    with st.spinner("Training models..."):
        res = get_models(df)
except Exception as err:
    st.error(f"Could not load or process the dataset: {err}")
    st.stop()

low, high = st.sidebar.slider(
    "Medium and high risk cut-offs", 0.0, 1.0, (0.2, 0.5), 0.05
)
lgd = st.sidebar.slider(
    "Assumed loss given default", 0.0, 1.0, 0.45, 0.05
)

df = df.assign(
    pd=res["pd"],
    risk=core.category(res["pd"], low, high),
)
df["expected_loss"] = core.expected_loss(df.pd, df.amount, lgd)

model = res["models"][res["best"]]
high_df = df[df.risk == "High"]

(st.warning if source.startswith("SYNTHETIC") else st.caption)(
    f"Data: {source}. Prototype for decision support, not for lending decisions."
)

st.title(page)

summary = [
    f"{len(df):,} loans with total exposure {df.amount.sum():,.0f} DM.",
    f"Observed bad-credit share in this sample: {df.default.mean():.1%}.",
    f"{len(high_df):,} loans are High risk, holding "
    f"{high_df.amount.sum() / df.amount.sum():.1%} of exposure.",
    f"Illustrative expected loss at LGD {lgd:.0%}: "
    f"{df.expected_loss.sum():,.0f} DM.",
    "Suggested action: review High risk loans first, starting with "
    "the largest expected loss.",
]


def kpis(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def by_group(col):
    return (
        df.groupby(col)
        .agg(
            loans=("amount", "size"),
            exposure=("amount", "sum"),
            observed_bad_rate=("default", "mean"),
            mean_pd=("pd", "mean"),
            expected_loss=("expected_loss", "sum"),
        )
        .reset_index()
    )


if page == "Executive overview":
    kpis(
        [
            ("Loans", f"{len(df):,}"),
            ("Exposure (DM)", f"{df.amount.sum():,.0f}"),
            ("Observed bad rate", f"{df.default.mean():.1%}"),
            ("High risk loans", f"{len(high_df):,}"),
        ]
    )

    st.plotly_chart(
        px.histogram(
            df,
            x="risk",
            color="risk",
            category_orders={"risk": ["Low", "Medium", "High"]},
        )
    )

    st.markdown("\n".join(f"- {s}" for s in summary))


elif page == "Credit risk analysis":
    st.plotly_chart(px.histogram(df, x="pd", color="risk", nbins=30))

    field = st.selectbox(
        "Explore a variable",
        core.FEATURES,
        index=core.FEATURES.index("amount"),
    )

    if field in core.NUMERIC:
        chart = px.box(df, x="default", y=field)
    else:
        chart = px.bar(
            by_group(field),
            x=field,
            y="observed_bad_rate",
        )

    st.plotly_chart(chart)

    st.plotly_chart(
        px.imshow(
            df[core.NUMERIC + ["default"]].corr(),
            text_auto=".2f",
        )
    )

    st.subheader("Assess a new application")
    st.caption("Category codes are defined in the dataset's code table.")

    with st.form("assess"):
        cols, values = st.columns(3), {}

        for i, f in enumerate(core.FEATURES):
            with cols[i % 3]:
                if f in core.NUMERIC:
                    values[f] = st.number_input(
                        f,
                        int(df[f].min()),
                        int(df[f].max()),
                        int(df[f].median()),
                    )
                else:
                    values[f] = st.selectbox(
                        f,
                        sorted(df[f].unique()),
                    )

        if st.form_submit_button("Assess risk"):
            row = pd.DataFrame([values])
            p = model.predict_proba(row)[0, 1]

            kpis(
                [
                    ("Estimated probability of default", f"{p:.1%}"),
                    ("Risk category", str(core.category(p, low, high))),
                ]
            )

            st.bar_chart(
                core.explain(model, row, df).head(6)
            )


elif page == "Portfolio intelligence":
    field = st.selectbox(
        "Group by",
        ["purpose", "employment_duration", "job", "housing", "risk"],
    )

    table = by_group(field)

    st.plotly_chart(
        px.treemap(
            table,
            path=[field],
            values="exposure",
            color="mean_pd",
        )
    )

    st.dataframe(table, hide_index=True)

    share = table.exposure / table.exposure.sum()

    kpis(
        [
            ("Concentration (HHI)", f"{(share ** 2).sum():.3f}"),
            ("Expected loss (DM)", f"{df.expected_loss.sum():,.0f}"),
        ]
    )

    stress = st.slider(
        "Stress scenario: multiply PD by",
        1.0,
        3.0,
        1.0,
        0.1,
    )

    stressed = core.expected_loss(
        (df.pd * stress).clip(upper=1),
        df.amount,
        lgd,
    ).sum()

    st.metric("Stressed expected loss (DM)", f"{stressed:,.0f}")


elif page == "Customer 360":
    query = st.text_input("Search customer ID")

    bands = st.multiselect(
        "Risk category",
        ["High", "Medium", "Low"],
        ["High", "Medium", "Low"],
    )

    view = df[
        df.customer_id.str.contains(
            query,
            case=False,
            regex=False,
        )
        & df.risk.isin(bands)
    ]

    view = view.sort_values("pd", ascending=False)

    st.dataframe(
        view[
            ["customer_id", "amount", "duration_months", "pd", "risk"]
        ],
        hide_index=True,
    )

    if view.empty:
        st.info("No customers match. Change the search or filters.")

    else:
        chosen = st.multiselect(
            "Compare or inspect",
            view.customer_id,
            [view.customer_id.iloc[0]],
        )

        picked = (
            df[df.customer_id.isin(chosen)]
            .set_index("customer_id")
        )

        st.dataframe(
            picked[["pd", "risk"] + core.FEATURES].T.astype(str)
        )

        action = {
            "High": "Manual review and monthly monitoring.",
            "Medium": "Quarterly review.",
            "Low": "Standard monitoring.",
        }

        for cid, rec in picked.iterrows():
            st.subheader(
                f"{cid}: {rec.risk} risk. {action[rec.risk]}"
            )

            st.caption(
                "Change in default probability compared with a typical "
                "value (not causal)."
            )

            st.bar_chart(
                core.explain(
                    model,
                    df[df.customer_id == cid],
                    df,
                ).head(6)
            )


elif page == "Model performance":
    st.success(
        f"Selected by cross-validated ROC-AUC: {res['best']}"
    )

    st.dataframe(
        res["metrics"].style.format("{:.3f}")
    )

    name = st.selectbox(
        "Model",
        res["metrics"].index,
        index=list(res["metrics"].index).index(res["best"]),
    )

    y, p = res["y_test"], res["probs"][name]

    cut = st.slider(
        "Decision threshold",
        0.05,
        0.95,
        0.5,
        0.05,
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        p >= cut,
    ).ravel()

    kpis(
        [
            ("Bad loans caught", tp),
            ("Bad loans missed", fn),
            ("Good loans flagged", fp),
            ("Good loans passed", tn),
        ]
    )

    st.caption(
        "A missed bad loan loses money; a flagged good loan loses "
        "business. Pick the threshold by their costs."
    )

    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)

    left, right = st.columns(2)

    left.plotly_chart(
        px.line(
            x=fpr,
            y=tpr,
            labels={
                "x": "False positive rate",
                "y": "True positive rate",
            },
            title="ROC",
        )
    )

    right.plotly_chart(
        px.line(
            x=rec,
            y=prec,
            labels={
                "x": "Recall",
                "y": "Precision",
            },
            title="Precision-recall",
        )
    )

    st.subheader(
        "Group check (audit only, these fields are not model inputs)"
    )

    for col in [c for c in core.SENSITIVE if c in df]:
        st.dataframe(
            df.groupby(col).agg(
                loans=("pd", "size"),
                observed_bad_rate=("default", "mean"),
                high_risk_share=(
                    "risk",
                    lambda r: (r == "High").mean(),
                ),
            )
        )


else:
    for line in summary:
        st.write("- " + line)

    export = df[
        ["customer_id", "amount", "pd", "risk", "expected_loss"]
    ]

    st.download_button(
        "Download assessments (CSV)",
        export.to_csv(index=False),
        "risk_assessments.csv",
    )

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=14)

    pdf.multi_cell(
        0,
        9,
        "Banking Risk Intelligence report",
        new_x="LMARGIN",
        new_y="NEXT",
    )

    pdf.set_font("Helvetica", size=10)

    for line in [
        f"Data: {source[:80]}",
        f"Model: {res['best']}",
    ] + summary:
        pdf.multi_cell(
            0,
            6,
            line.encode("latin-1", "replace").decode("latin-1"),
            new_x="LMARGIN",
            new_y="NEXT",
        )

    st.download_button(
        "Download report (PDF)",
        bytes(pdf.output()),
        "risk_report.pdf",
        "application/pdf",
    )
