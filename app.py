
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ShopSense AI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. THEME SETTINGS
# =========================================================

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

dark_mode = st.sidebar.toggle(
    "Dark Mode",
    key="dark_mode"
)

if dark_mode:
    theme = {
        "background": "#061426",
        "sidebar": "#03101f",
        "card": "#0b2038",
        "text": "#f5f8ff",
        "muted": "#b6cce2",
        "border": "#1b3b5c",
        "accent": "#42b9ff",
        "chart_text": "#ffffff",
        "grid": "#29435e"
    }
else:
    theme = {
        "background": "#f2f6fc",
        "sidebar": "#e4edf8",
        "card": "#ffffff",
        "text": "#14273f",
        "muted": "#4a6078",
        "border": "#d2deec",
        "accent": "#0878dc",
        "chart_text": "#172b45",
        "grid": "#d2deec"
    }

background = theme["background"]
sidebar_color = theme["sidebar"]
card_color = theme["card"]
text_color = theme["text"]
muted_color = theme["muted"]
border_color = theme["border"]
accent_color = theme["accent"]
chart_text = theme["chart_text"]
grid_color = theme["grid"]

# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown(
    f"""
    <style>

    .stApp {{
        background-color: {background};
        color: {text_color};
    }}

    [data-testid="stAppViewContainer"] {{
        background-color: {background};
    }}

    [data-testid="stHeader"] {{
        background-color: {background};
    }}

    [data-testid="stSidebar"] {{
        background-color: {sidebar_color};
        border-right: 1px solid {border_color};
    }}

    [data-testid="stSidebar"] * {{
        color: {text_color};
    }}

    .block-container {{
        max-width: 1500px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }}

    h1, h2, h3, h4 {{
        color: {text_color} !important;
    }}

    .stMarkdown p,
    .stMarkdown li,
    p,
    label,
    [data-testid="stWidgetLabel"],
    [data-testid="stCaptionContainer"] {{
        color: {muted_color} !important;
    }}

    [data-testid="stAlert"] {{
        background-color: {card_color};
        color: {text_color};
        border: 1px solid {border_color};
    }}

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span {{
        color: {text_color} !important;
    }}

    .status-active {{
        background-color: {card_color};
        border: 1px solid {border_color};
        border-left: 4px solid #16a34a;
        border-radius: 8px;
        color: {text_color} !important;
        font-weight: 600;
        padding: 0.65rem 1rem;
        text-align: center;
    }}

    [data-testid="stMetric"] {{
        background-color: {card_color};
        border: 1px solid {border_color};
        padding: 18px;
        border-radius: 12px;
    }}

    [data-testid="stMetricLabel"] {{
        color: {muted_color} !important;
    }}

    [data-testid="stMetricValue"] {{
        color: {accent_color} !important;
    }}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        border-color: {border_color};
        border-radius: 12px;
    }}

    .stButton > button {{
        background: linear-gradient(90deg, #0878dc, #08b5c9);
        color: white;
        border: none;
        border-radius: 8px;
        min-height: 40px;
        font-weight: 600;
    }}

    .stButton > button:hover {{
        background: #086fc0;
        color: white;
        border: none;
    }}

    .stTextInput input,
    .stNumberInput input {{
        background-color: {card_color};
        color: {text_color};
        border: 1px solid {border_color};
    }}

    .stTextInput input::placeholder,
    .stNumberInput input::placeholder {{
        color: {muted_color};
        opacity: 1;
    }}

    [data-baseweb="select"] > div {{
        background-color: {card_color};
        color: {text_color};
        border-color: {border_color};
    }}

    [data-baseweb="select"] [role="option"] {{
        background-color: {card_color};
        color: {text_color};
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid {border_color};
        border-radius: 10px;
    }}

    hr {{
        border-color: {border_color};
    }}

    </style>
    """,
    unsafe_allow_html=True
)

# =========================================================
# 4. LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    retail = pd.read_csv(
        "data/processed/cleaned_retail.csv"
    )

    segments = pd.read_csv(
        "data/processed/customer_segments.csv"
    )

    retail["InvoiceDate"] = pd.to_datetime(
        retail["InvoiceDate"]
    )

    segments["CustomerID"] = segments["CustomerID"].astype(int)

    segments["Cluster"] = segments["Cluster"].astype(int)

    return retail, segments


@st.cache_resource
def load_recommendation_model():

    return joblib.load(
        "models/product_recommendation.pkl"
    )


try:

    retail, segments = load_data()

    recommendation_data = load_recommendation_model()

except Exception as error:

    st.error("Unable to load project data or recommendation model.")

    st.exception(error)

    st.stop()


# =========================================================
# 5. PROJECT STATISTICS
# =========================================================

total_customers = retail["CustomerID"].nunique()

total_products = retail["StockCode"].nunique()

total_revenue = retail["TotalAmount"].sum()

total_orders = retail["InvoiceNo"].nunique()

average_order_value = (
    total_revenue / total_orders
    if total_orders > 0 else 0
)

cluster_counts = (
    segments["Cluster"]
    .value_counts()
    .sort_index()
)

cluster_names = {
    0: "Regular Customers",
    1: "At-Risk Customers",
    2: "VIP Customers",
    3: "Loyal Customers"
}

cluster_colors = {
    0: "#08b9c9",
    1: "#3185ed",
    2: "#f43f70",
    3: "#f5c542"
}

# =========================================================
# 6. TABLE STYLING
# =========================================================

def style_table(data):

    return (
        data.style
        .set_properties(
            **{
                "background-color": card_color,
                "color": text_color,
                "border-color": border_color,
                "text-align": "left"
            }
        )
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", sidebar_color),
                    ("color", text_color),
                    ("border-color", border_color),
                    ("padding", "10px")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "8px")
                ]
            }
        ])
    )


# =========================================================
# 7. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("## 🛍️ ShopSense AI")

    st.caption("Smart Retail Analytics")

    st.divider()

    st.markdown("### MAIN MENU")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Customers",
            "Products",
            "Recommendations",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("AI POWERED RETAIL PLATFORM")

    st.caption(
        "Customer Analytics & Product Intelligence"
    )


# =========================================================
# 8. TOP HEADER
# =========================================================

header_col1, header_col2 = st.columns([3, 1])

with header_col1:

    st.title("ShopSense AI")

    st.caption(
        "Intelligent Customer Segmentation & Product Recommendations"
    )

with header_col2:

    st.markdown("")

    st.markdown(
        '<div class="status-active" role="status">System Active</div>',
        unsafe_allow_html=True
    )

st.divider()


# =========================================================
# 9. DASHBOARD PAGE
# =========================================================

if page == "Dashboard":

    st.header("Dashboard Overview")

    st.caption(
        "Monitor customer behaviour, revenue and product performance."
    )

    # TOP METRIC CARDS

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

    with col2:
        st.metric(
            "Total Products",
            f"{total_products:,}"
        )

    with col3:
        st.metric(
            "Total Revenue",
            f"£{total_revenue:,.0f}"
        )

    with col4:
        st.metric(
            "Total Orders",
            f"{total_orders:,}"
        )

    st.divider()

    # CUSTOMER SEGMENTATION

    st.subheader("Customer Segmentation Overview")

    left, right = st.columns(
        [1.8, 1],
        gap="large"
    )

    with left:

        with st.container(border=True):

            st.markdown("#### Customer Distribution by Segment")

            labels = [
                cluster_names.get(
                    int(cluster),
                    f"Cluster {cluster}"
                )
                for cluster in cluster_counts.index
            ]

            colors = [
                cluster_colors.get(
                    int(cluster),
                    "#38bdf8"
                )
                for cluster in cluster_counts.index
            ]

            fig, ax = plt.subplots(figsize=(7, 5))

            fig.patch.set_facecolor(card_color)
            ax.set_facecolor(card_color)

            ax.pie(
                cluster_counts.values,
                startangle=90,
                colors=colors,
                radius=0.9,
                wedgeprops={
                    "edgecolor": card_color,
                    "linewidth": 2
                }
            )

            ax.axis("equal")

            plt.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

            # LEGEND BELOW THE CHART

            for cluster_id, count in cluster_counts.items():

                name = cluster_names.get(
                    int(cluster_id),
                    f"Cluster {cluster_id}"
                )

                percentage = (
                    count / len(segments) * 100
                )

                color = cluster_colors.get(
                    int(cluster_id),
                    "#38bdf8"
                )

                st.markdown(
                    f":{ 'blue' if cluster_id == 1 else 'green' }[{name}] — "
                    f"**{count:,} customers ({percentage:.1f}%)**"
                )

    with right:

        st.markdown("#### Customer Segments")

        for cluster_id, count in cluster_counts.items():

            name = cluster_names.get(
                int(cluster_id),
                f"Cluster {cluster_id}"
            )

            percentage = (
                count / len(segments) * 100
            )

            color = cluster_colors.get(
                int(cluster_id),
                "#38bdf8"
            )

            with st.container(border=True):

                st.caption(name)

                st.subheader(f"{count:,}")

                st.caption(
                    f"{percentage:.1f}% of customers"
                )

                st.progress(
                    min(float(percentage / 100), 1.0)
                )

    st.divider()

    # REVENUE BY COUNTRY

    st.subheader("Revenue by Country")

    country_revenue = (
        retail.groupby("Country")["TotalAmount"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    fig.patch.set_facecolor(card_color)
    ax.set_facecolor(card_color)

    ax.barh(
        country_revenue.index[::-1],
        country_revenue.values[::-1],
        color="#3185ed"
    )

    ax.set_xlabel(
        "Revenue (£)",
        color=chart_text
    )

    ax.set_title(
        "Top 10 Countries by Revenue",
        color=chart_text
    )

    ax.tick_params(colors=chart_text)

    for spine in ax.spines.values():
        spine.set_color(grid_color)

    ax.grid(
        axis="x",
        color=grid_color,
        alpha=0.4
    )

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    st.divider()

    # RECENT TRANSACTIONS

    st.subheader("Recent Transactions")

    recent = (
        retail.sort_values(
            "InvoiceDate",
            ascending=False
        )
        .head(10)
    )

    transaction_columns = [
        "InvoiceNo",
        "CustomerID",
        "Description",
        "Quantity",
        "TotalAmount",
        "Country"
    ]

    st.dataframe(
        style_table(
            recent[transaction_columns]
        ),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 10. CUSTOMERS PAGE
# =========================================================

elif page == "Customers":

    st.header("Customer Analytics")

    st.caption(
        "Explore customer purchase behaviour and AI-generated segments."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        f"{len(segments):,}"
    )

    col2.metric(
        "Average Spending",
        f"£{segments['Monetary'].mean():,.2f}"
    )

    col3.metric(
        "Average Frequency",
        f"{segments['Frequency'].mean():.1f}"
    )

    st.divider()

    selected_segment = st.selectbox(
        "Filter Customers by Segment",
        ["All Segments"] + list(cluster_names.values())
    )

    filtered = segments.copy()

    if selected_segment != "All Segments":

        selected_cluster = next(
            key
            for key, value in cluster_names.items()
            if value == selected_segment
        )

        filtered = filtered[
            filtered["Cluster"] == selected_cluster
        ]

    st.subheader(
        f"Showing {len(filtered):,} Customers"
    )

    display_data = filtered.copy()

    display_data["Segment"] = (
        display_data["Cluster"]
        .map(cluster_names)
    )

    customer_columns = [
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "Segment"
    ]

    st.dataframe(
        style_table(
            display_data[customer_columns]
        ),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Customer Segment Summary")

    summary = (
        segments.groupby("Cluster")[
            ["Recency", "Frequency", "Monetary"]
        ]
        .mean()
        .round(2)
        .reset_index()
    )

    summary["Segment"] = (
        summary["Cluster"]
        .map(cluster_names)
    )

    st.dataframe(
        style_table(summary),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 11. PRODUCTS PAGE
# =========================================================

elif page == "Products":

    st.header("Product Analytics")

    st.caption(
        "Explore product performance and sales trends."
    )

    product_sales = (
        retail.groupby("Description")
        .agg(
            Total_Quantity=("Quantity", "sum"),
            Total_Revenue=("TotalAmount", "sum"),
            Orders=("InvoiceNo", "nunique")
        )
        .sort_values(
            "Total_Revenue",
            ascending=False
        )
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Products",
        f"{total_products:,}"
    )

    col2.metric(
        "Average Order Value",
        f"£{average_order_value:,.2f}"
    )

    st.divider()

    st.subheader("Top 10 Products by Revenue")

    top_products = product_sales.head(10)

    fig, ax = plt.subplots(figsize=(10, 5))

    fig.patch.set_facecolor(card_color)
    ax.set_facecolor(card_color)

    ax.barh(
        top_products.index[::-1],
        top_products["Total_Revenue"].values[::-1],
        color="#08b9c9"
    )

    ax.set_xlabel(
        "Revenue (£)",
        color=chart_text
    )

    ax.set_title(
        "Best Performing Products",
        color=chart_text
    )

    ax.tick_params(
        colors=chart_text,
        labelsize=8
    )

    for spine in ax.spines.values():
        spine.set_color(grid_color)

    ax.grid(
        axis="x",
        color=grid_color,
        alpha=0.4
    )

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    st.divider()

    st.subheader("Product Details")

    search_product = st.text_input(
        "Search Product",
        placeholder="Enter product name..."
    )

    filtered_products = product_sales.copy()

    if search_product:

        filtered_products = filtered_products[
            filtered_products.index.str.contains(
                search_product,
                case=False,
                na=False
            )
        ]

    st.dataframe(
        style_table(
            filtered_products.reset_index()
        ),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 12. RECOMMENDATIONS PAGE
# =========================================================

elif page == "Recommendations":

    st.header("AI Product Recommendations")

    st.caption(
        "Find similar products using customer purchasing patterns."
    )

    try:

        product_codes = list(
            recommendation_data["product_codes"]
        )

        product_names = (
            recommendation_data["product_names"]
        )

        similarity_matrix = np.asarray(
            recommendation_data["similarity_matrix"]
        )

        if len(product_codes) == 0:
            st.warning("No products are available for recommendations.")
            st.stop()

        if similarity_matrix.shape != (
            len(product_codes),
            len(product_codes)
        ):
            st.error("The recommendation model has an unexpected matrix shape.")
            st.stop()

    except Exception as error:

        st.error("Unable to read the recommendation model.")

        st.exception(error)

        st.stop()

    product_options = sorted(
        product_codes,
        key=lambda code: str(
            product_names.get(code, code)
        ).lower()
    )

    selected_product = st.selectbox(
        "Choose a Product",
        product_options,
        format_func=lambda code: (
            str(
                product_names.get(
                    code,
                    "Unknown Product"
                )
            )
            + " (" + str(code) + ")"
        )
    )

    number_of_recommendations = st.slider(
        "Number of Recommendations",
        min_value=3,
        max_value=10,
        value=5
    )

    if st.button(
        "Generate Recommendations",
        use_container_width=True
    ):

        product_index = product_codes.index(
            selected_product
        )

        scores = similarity_matrix[product_index]

        similar_indices = np.argsort(scores)[::-1]

        similar_indices = [
            index
            for index in similar_indices
            if index != product_index
        ]

        st.divider()

        st.subheader("Selected Product")

        with st.container(border=True):

            st.markdown(
                f"### {product_names.get(selected_product, 'Unknown Product')}"
            )

            st.caption(
                f"Product Code: {selected_product}"
            )

        st.subheader("Recommended Products")

        for rank, index in enumerate(
            similar_indices[:number_of_recommendations],
            start=1
        ):

            code = product_codes[index]

            name = product_names.get(
                code,
                "Unknown Product"
            )

            score = float(scores[index])

            with st.container(border=True):

                left, right = st.columns([4, 1])

                with left:

                    st.caption(
                        f"RECOMMENDATION #{rank}"
                    )

                    st.markdown(
                        f"**{name}**"
                    )

                    st.caption(
                        f"Product Code: {code}"
                    )

                with right:

                    st.metric(
                        "Similarity",
                        f"{score:.4f}"
                    )


# =========================================================
# 13. ABOUT PAGE
# =========================================================

elif page == "About":

    st.header("About ShopSense AI")

    st.caption(
        "An intelligent retail analytics and product recommendation platform."
    )

    with st.container(border=True):

        st.title("ShopSense AI")

        st.write(
            "ShopSense AI analyses customer purchasing behaviour "
            "and helps identify customer groups and similar products."
        )

    st.subheader("Project Features")

    feature_col1, feature_col2 = st.columns(2)

    with feature_col1:

        with st.container(border=True):

            st.subheader("Customer Segmentation")

            st.write(
                "K-Means clustering groups customers using "
                "Recency, Frequency and Monetary values."
            )

    with feature_col2:

        with st.container(border=True):

            st.subheader("Product Recommendations")

            st.write(
                "Cosine similarity identifies products with "
                "similar customer purchasing patterns."
            )

    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "Pandas",
        "NumPy",
        "Scikit-learn",
        "K-Means Clustering",
        "Cosine Similarity",
        "Matplotlib",
        "Streamlit",
        "Joblib"
    ]

    cols = st.columns(3)

    for index, technology in enumerate(technologies):

        with cols[index % 3]:

            with st.container(border=True):

                st.markdown(
                    f"**{technology}**"
                )

    st.subheader("Dataset")

    st.write(
        "Online Retail Dataset from the UCI Machine Learning Repository."
    )

    st.subheader("Project Information")

    st.write("Project: ShopSense AI")

    st.write("Category: Artificial Intelligence and Machine Learning")

    st.write("Application: Customer Analytics and Product Recommendations")


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.caption(
    "© 2026 ShopSense AI | AI Powered Retail Analytics"
)
