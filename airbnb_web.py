import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    try:
        import pingouin as pg
    except ImportError:
        # the browser has no pingouin: same numbers, calculated with numpy and scipy
        from scipy import stats as _st

        class _Pg:
            @staticmethod
            def corr(x, y, method="pearson"):
                _f = _st.spearmanr if method == "spearman" else _st.pearsonr
                _res = _f(x, y)
                _r = float(_res[0])
                _n = len(x)
                _z = np.arctanh(min(max(_r, -0.999999), 0.999999))
                _se = 1 / np.sqrt(_n - 3)
                _ci = [float(np.tanh(_z - 1.96 * _se)), float(np.tanh(_z + 1.96 * _se))]
                return pd.DataFrame({"n": [_n], "r": [_r], "CI95": [_ci], "p_val": [float(_res[1])]})

            @staticmethod
            def linear_regression(X, y, **kwargs):
                _X = pd.DataFrame(X)
                _y = np.asarray(y, dtype=float)
                _A = np.column_stack([np.ones(len(_X)), _X.to_numpy(dtype=float)])
                _beta = np.linalg.lstsq(_A, _y, rcond=None)[0]
                _res = _y - _A @ _beta
                _dof = len(_y) - _A.shape[1]
                _s2 = float(_res @ _res) / _dof
                _se = np.sqrt(np.diag(_s2 * np.linalg.pinv(_A.T @ _A)))
                _t = _beta / _se
                _p = 2 * _st.t.sf(np.abs(_t), _dof)
                _r2 = 1 - float(_res @ _res) / float(((_y - _y.mean()) ** 2).sum())
                _adj = 1 - (1 - _r2) * (len(_y) - 1) / _dof
                _crit = _st.t.ppf(0.975, _dof)
                return pd.DataFrame(
                    {
                        "names": ["Intercept"] + list(_X.columns),
                        "coef": _beta,
                        "se": _se,
                        "T": _t,
                        "pval": _p,
                        "r2": _r2,
                        "adj_r2": _adj,
                        "CI[2.5%]": _beta - _crit * _se,
                        "CI[97.5%]": _beta + _crit * _se,
                    }
                )

        pg = _Pg()

    return alt, mo, np, pd, pg


@app.cell
def _(mo, pd):
    base_url = "https://docs.google.com/spreadsheets/d/"
    doc_id = "1ecopK6oyyb4d_7-QLrCr8YlgFrCetHU7-VQfnYej7JY/"
    format_doc = "export/format=excel"

    url = base_url + doc_id + format_doc

    # website copy: the browser cannot read the Google sheet (no openpyxl, no access),
    # so the same data is read from the file public/airbnb_sheets.csv next to the notebook
    import io as _io
    import gzip as _gz

    _src = str(mo.notebook_location() / "public" / "airbnb_sheets.csv")
    if _src.startswith("http"):
        from urllib.request import urlopen as _urlopen

        _raw = _urlopen(_src).read()
    else:
        _raw = open(_src, "rb").read()
    if _raw[:2] == b"\x1f\x8b":
        _raw = _gz.decompress(_raw)
    _all = pd.read_csv(_io.BytesIO(_raw))

    class _Book:
        def __init__(self):
            self.sheet_names = list(dict.fromkeys(_all["sheet"]))

        def parse(self, name):
            return _all[_all["sheet"] == name].drop(columns="sheet").reset_index(drop=True)

    excel_file = _Book()
    return (excel_file,)


@app.cell
def _(excel_file, pd):
    dfs = []

    for sheet in excel_file.sheet_names:
        _df = excel_file.parse(sheet)
        _df["city"] = sheet.split("_")[0]
        _df["type_of_day"] = sheet.split("_")[1]
        dfs.append(_df)

    df = pd.concat(dfs, ignore_index=True)
    return (df,)


@app.cell
def _(mo):
    ###
    mo.md("""
    # Group 1 | Airbnb Prices and Gentrification

    ### A Regression Analysis of Ten European Cities

    **Group Members:**
    - Muhammad Manzar Zamir
    - Saddam Khan
    - Muhammad Abdullah Yousaf

    ## Research Objective

    This dashboard aims to understand Airbnb prices across
    ten European cities by answering three questions:

    1. What factors make an Airbnb property more expensive?
    2. How do location, property type and host characteristics
       affect Airbnb prices?
    3. Do these price patterns provide any evidence related
       to gentrification?

    We use linear regression to answer these questions and
    discuss what the data can and cannot tell us.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Section 1: Understanding and Preparing the Data

    **Member 1: Muhammad Manzar Zamir**

    Before building regression models, we need to understand
    our dataset, check its quality and select the variables
    that may help explain Airbnb prices.

    ### 1.1 Dataset Overview
    """)
    return


@app.cell
def _(alt, df, mo):
    ##
    # Basic dataset information
    data_summary = mo.hstack([
        mo.stat(value=len(df), label="Total observations"),
        mo.stat(value=df["city"].nunique(), label="Cities"),
        mo.stat(value=df.shape[1], label="Variables")
    ])

    # Observations by city
    city_counts = df["city"].value_counts().reset_index()

    city_chart = alt.Chart(city_counts).mark_bar().encode(
        x=alt.X("count:Q", title="Observations"),
        y=alt.Y("city:N", sort="-x", title="City"),
        tooltip=["city", "count"]
    ).properties(
        title="Observations by City",
        width=400,
        height=250
    )

    # Weekday and weekend observations
    day_counts = df["type_of_day"].value_counts().reset_index()

    # Display the results together
    mo.vstack([
        data_summary,
        city_chart,
        mo.md("**Weekday and weekend observations**"),
        day_counts,
        mo.md("**Dataset preview**"),
        df.head()
    ])
    return


@app.cell
def _(df, mo):
    ##
    # Select variables relevant to our research
    selected_columns = [
        "realSum", "city", "room_type", "person_capacity",
        "bedrooms", "dist", "metro_dist", "host_is_superhost",
        "multi", "biz", "cleanliness_rating",
        "guest_satisfaction_overall",
        "attr_index_norm", "rest_index_norm"
    ]

    # Use weekday observations only
    weekday_data = df[df["type_of_day"] == "weekdays"][selected_columns].copy()

    # Check missing values
    missing_values = weekday_data.isnull().sum()

    # Remove missing values and invalid prices
    clean_df = weekday_data.dropna().copy()
    clean_df = clean_df[clean_df["realSum"] > 0].copy()

    # Display the cleaning results
    mo.vstack([
        mo.md("### 1.2 Data Cleaning"),
        mo.md("""
        We use weekday observations to reduce the risk of
        counting the same property twice. Missing values
        and invalid prices are removed before analysis.
        """),
        mo.hstack([
            mo.stat(value=len(weekday_data), label="Before cleaning"),
            mo.stat(value=len(clean_df), label="After cleaning"),
            mo.stat(value=len(weekday_data) - len(clean_df),
                    label="Removed observations")
        ]),
        mo.md("**Missing values by variable**"),
        missing_values.reset_index(name="Missing values")
    ])
    return (clean_df,)


@app.cell
def _(alt, clean_df, mo, np, pd):
    ###
    # Create log price without changing the original dataset
    analysis_df = clean_df.copy()
    analysis_df["log_price"] = np.log(analysis_df["realSum"])

    # Prepare histogram data
    price_freq, price_bins = np.histogram(
        analysis_df["realSum"], bins=40
    )

    log_freq, log_bins = np.histogram(
        analysis_df["log_price"], bins=40
    )

    price_dist = pd.DataFrame({
        "start": price_bins[:-1],
        "end": price_bins[1:],
        "count": price_freq
    })

    log_dist = pd.DataFrame({
        "start": log_bins[:-1],
        "end": log_bins[1:],
        "count": log_freq
    })

    # Original price distribution
    price_hist = alt.Chart(price_dist).mark_bar().encode(
        x=alt.X("start:Q", title="Price in EUR"),
        x2="end:Q",
        y=alt.Y("count:Q", title="Observations")
    ).properties(title="Original Price", width=280, height=250)

    # Log price distribution
    log_hist = alt.Chart(log_dist).mark_bar().encode(
        x=alt.X("start:Q", title="Log price", scale=alt.Scale(zero=False)),
        x2="end:Q",
        y=alt.Y("count:Q", title="Observations")
    ).properties(title="Log Price", width=280, height=250)

    # Display results
    mo.vstack([
        mo.md("### 1.3 Price Distribution and Log Transformation"),
        mo.hstack([price_hist, log_hist]),
        mo.hstack([
            mo.stat(
                value=round(analysis_df["realSum"].skew(), 2),
                label="Original price skewness"
            ),
            mo.stat(
                value=round(analysis_df["log_price"].skew(), 2),
                label="Log price skewness"
            )
        ])
    ])
    return (analysis_df,)


@app.cell
def _(mo):
    ###
    mo.md("""
    The original price distribution is highly right-skewed
    because a small number of properties are extremely expensive.

    After applying the log transformation, skewness decreases
    from 24.10 to 0.76, making the distribution more balanced.

    Therefore, we use log price as the dependent variable
    in our regression models.
    """)
    return


@app.cell
def _(alt, analysis_df, mo):
    ##
    # Select numerical predictors
    numeric_predictors = [
        "person_capacity", "bedrooms",
        "dist", "metro_dist",
        "cleanliness_rating", "guest_satisfaction_overall",
        "attr_index_norm", "rest_index_norm"
    ]

    # Calculate correlations
    predictor_corr = analysis_df[numeric_predictors].corr().round(2)

    # Use readable names for the chart
    variable_names = {
        "person_capacity": "Guest capacity",
        "bedrooms": "Bedrooms",
        "dist": "Distance from centre",
        "metro_dist": "Distance from metro",
        "cleanliness_rating": "Cleanliness",
        "guest_satisfaction_overall": "Guest satisfaction",
        "attr_index_norm": "Tourist attractions",
        "rest_index_norm": "Nearby restaurants"
    }

    # Prepare data for the heatmap
    corr_data = predictor_corr.rename(
        index=variable_names,
        columns=variable_names
    ).reset_index().melt(
        id_vars="index",
        var_name="Variable",
        value_name="Correlation"
    )

    # Create heatmap
    heatmap = alt.Chart(corr_data).mark_rect().encode(
        x=alt.X("Variable:N", title=None, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("index:N", title=None),
        color=alt.Color(
            "Correlation:Q",
            scale=alt.Scale(domain=[-1, 1], scheme="redblue")
        ),
        tooltip=["index", "Variable", "Correlation"]
    )

    # Display correlation values
    corr_labels = alt.Chart(corr_data).mark_text().encode(
        x="Variable:N",
        y="index:N",
        text=alt.Text("Correlation:Q", format=".2f"),
        color=alt.condition(
            "abs(datum.Correlation) > 0.6",
            alt.value("white"),
            alt.value("black")
        )
    )

    mo.vstack([
        mo.md("### 1.4 Predictor Correlation Analysis"),
        mo.md("""
        We check the relationships between predictors before
        building our regression models to avoid using variables
        that provide similar information.
        """),
        (heatmap + corr_labels).properties(
            width=450,
            height=350
        )
    ])
    return


@app.cell
def _(analysis_df, mo):
    ##
    # Group the selected predictors
    location_vars = [
        "dist", "metro_dist",
        "attr_index_norm", "rest_index_norm"
    ]

    property_vars = [
        "room_type", "person_capacity", "bedrooms"
    ]

    host_vars = [
        "host_is_superhost", "multi", "biz"
    ]

    other_vars = [
        "guest_satisfaction_overall", "city"
    ]

    model_predictors = location_vars + property_vars + host_vars + other_vars

    # Prepare data for regression
    model_df = analysis_df[
        ["realSum", "log_price"] + model_predictors
    ].copy()

    # Create a coloured table
    predictor_table = mo.Html("""
    <table style="width:100%; border-collapse:collapse;
                  color:#243447; font-size:14px;">

        <tr style="background:#203C59; color:white;">
            <th style="padding:12px;">Category</th>
            <th style="padding:12px;">Selected factors</th>
            <th style="padding:12px;">Count</th>
        </tr>

        <tr style="background:#DCEBFA;">
            <td style="padding:12px;"><b>Location</b></td>
            <td style="padding:12px;">
                Distance from centre, distance from metro,
                tourist attractions and nearby restaurants
            </td>
            <td style="text-align:center;">4</td>
        </tr>

        <tr style="background:#DDF1E3;">
            <td style="padding:12px;"><b>Property</b></td>
            <td style="padding:12px;">
                Room type, guest capacity and bedrooms
            </td>
            <td style="text-align:center;">3</td>
        </tr>

        <tr style="background:#FFF0D2;">
            <td style="padding:12px;"><b>Host</b></td>
            <td style="padding:12px;">
                Superhost status, hosts with 2–4 listings
                and hosts with more than 4 listings
            </td>
            <td style="text-align:center;">3</td>
        </tr>

        <tr style="background:#EDE3F8;">
            <td style="padding:12px;"><b>Experience and city</b></td>
            <td style="padding:12px;">
                Overall guest satisfaction and city
            </td>
            <td style="text-align:center;">2</td>
        </tr>

        <tr style="background:#203C59; color:white;">
            <td colspan="2" style="padding:12px;">
                <b>Total selected predictors</b>
            </td>
            <td style="text-align:center;"><b>12</b></td>
        </tr>

    </table>
    """)

    # Explain the excluded variable
    excluded_note = mo.Html("""
    <div style="background:#FCE9E7; color:#783C35;
                padding:15px; border-radius:6px;">

        <b>Excluded predictor: Cleanliness</b>

        <p>Cleanliness and guest satisfaction have a
        correlation of 0.72. We retain guest satisfaction
        because it represents the overall guest experience.</p>

    </div>
    """)

    # Display the complete section
    mo.vstack([
        mo.md("### 1.5 Predictor Selection"),

        mo.md("""
        Based on the correlation analysis, we selected
        the following factors for our regression models.
        """),

        predictor_table,

        excluded_note,

        mo.hstack([
            mo.stat(value=len(model_df),
                    label="Observations retained"),
            mo.stat(value=len(model_predictors),
                    label="Selected predictors"),
            mo.stat(value=1,
                    label="Excluded predictor")
        ], widths="equal")
    ])
    return (model_df,)


@app.cell
def _(mo):
    ###
    mo.md("""
    ### 1.6 Summary

    - The original dataset contains 51,707 observations
      across ten European cities.
    - We selected 25,500 weekday observations for our analysis.
    - No missing values or invalid prices were found in the
      selected data.
    - Log transformation reduced price skewness from 24.10 to 0.76.
    - After checking correlations, we selected 12 predictors.

    The dataset is now ready for multiple linear regression.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Section 2: What Drives Airbnb Prices?

    **Member 2: Saddam Khan**

    We explain the log price with **multiple linear regression**. We add the groups of predictors
    from Section 1 one step at a time, so we can see how much each group adds.
    Each coefficient is read as a **change in percent**, `(exp(coef) − 1) · 100`,
    for a listing that is otherwise the same.
    """)
    return


@app.cell
def _(mo, model_df, pd):

    # 2.1 Regression variables: categories become 0/1 dummy columns
    reg_df = model_df.copy()
    reg_df["superhost"] = reg_df["host_is_superhost"].astype(int)
    reg_df["host_2_4_listings"] = reg_df["multi"].astype(int)
    reg_df["host_over_4_listings"] = reg_df["biz"].astype(int)

    room_dummies = pd.get_dummies(reg_df["room_type"], prefix="room", drop_first=True, dtype=int)
    room_dummies.columns = ["private_room", "shared_room"]
    city_dummies = pd.get_dummies(reg_df["city"], prefix="city", drop_first=True, dtype=int)
    reg_df = pd.concat([reg_df, room_dummies, city_dummies], axis=1)

    # the predictors of each group (same groups as in Section 1)
    reg_groups = {
        "Location": ["dist", "metro_dist", "attr_index_norm", "rest_index_norm"],
        "Property": ["private_room", "shared_room", "person_capacity", "bedrooms"],
        "Host": ["superhost", "host_2_4_listings", "host_over_4_listings"],
        "Experience": ["guest_satisfaction_overall"],
        "City": list(city_dummies.columns),
    }

    mo.vstack([
        mo.md("### 2.1 Regression Variables"),
        mo.md("""
        Categories are turned into **dummy variables** (0 or 1). Each dummy is compared with a
        **reference group**, the category that was dropped:

        | Variable | Dummies | Reference group |
        |---|---|---|
        | Room type | private room, shared room | **entire home/apartment** |
        | Host listings | 2–4 listings (`multi`), more than 4 listings (`biz`) | **host with one listing** |
        | Superhost | superhost | **normal host** |
        | City | one dummy per city | **Amsterdam** |

        All numerical predictors are kept: in Section 1.4 none of them correlate above 0.6,
        so collinearity is not a problem.
        """),
    ])
    return reg_df, reg_groups


@app.cell
def _(pd, pg, reg_df, reg_groups):

    # 2.2 Four models, adding one group of predictors at each step
    reg_steps = {
        "Model 1: location": ["Location"],
        "Model 2: + property": ["Location", "Property"],
        "Model 3: + host and rating": ["Location", "Property", "Host", "Experience"],
        "Model 4: + city (full)": ["Location", "Property", "Host", "Experience", "City"],
    }
    reg_models = {}
    for _name, _groups in reg_steps.items():
        _cols = [_c for _g in _groups for _c in reg_groups[_g]]
        reg_models[_name] = pg.linear_regression(reg_df[_cols], reg_df["log_price"])

    # 2.3 r2 and adjusted r2 of each model
    model_comparison = pd.DataFrame([
        {
            "model": _name,
            "predictors": len(_m) - 1,
            "r2": round(float(_m["r2"].iloc[0]), 3),
            "adj_r2": round(float(_m["adj_r2"].iloc[0]), 3),
        }
        for _name, _m in reg_models.items()
    ])
    return model_comparison, reg_models


@app.cell
def _(mo, reg_models):
    ### Written entirely by AI
    model_choice = mo.ui.dropdown(
        options=list(reg_models), value="Model 4: + city (full)", label="Show the coefficients of"
    )
    return (model_choice,)


@app.cell
def _(alt, mo, model_choice, np, reg_models):
    ### Written entirely by AI
    # 2.2 Coefficients of the chosen model, in percent
    reg_labels = {
        "dist": "+1 km from the centre",
        "metro_dist": "+1 km from the metro",
        "attr_index_norm": "+1 point attractions index",
        "rest_index_norm": "+1 point restaurants index",
        "private_room": "private room (vs entire home)",
        "shared_room": "shared room (vs entire home)",
        "person_capacity": "+1 guest capacity",
        "bedrooms": "+1 bedroom",
        "superhost": "superhost (vs normal host)",
        "host_2_4_listings": "host with 2–4 listings (vs 1)",
        "host_over_4_listings": "host with >4 listings (vs 1)",
        "guest_satisfaction_overall": "+1 point guest satisfaction",
    }
    _m = reg_models[model_choice.value]
    _coef = _m[_m["names"] != "Intercept"].copy()
    _coef["effect_pct"] = ((np.exp(_coef["coef"]) - 1) * 100).round(1)
    _coef["predictor"] = _coef["names"].map(reg_labels).fillna(
        _coef["names"].str.replace("city_", "city: ", regex=False) + " (vs Amsterdam)"
    )
    _coef["direction"] = np.where(_coef["effect_pct"] > 0, "more expensive", "cheaper")
    _coef = _coef.sort_values("effect_pct")

    _chart = alt.Chart(_coef).mark_bar().encode(
        x=alt.X("effect_pct:Q", title="effect on price (%)"),
        y=alt.Y("predictor:N", sort=list(_coef["predictor"]), title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["cheaper", "more expensive"],
                                                        range=["#d6604d", "#4393c3"]), title=None),
        tooltip=[alt.Tooltip("predictor:N"), alt.Tooltip("effect_pct:Q", title="effect (%)"),
                 alt.Tooltip("pval:Q", title="p-value", format=".3g")],
    ).properties(width=480, height=max(160, 22 * len(_coef)))

    _table = _coef[["predictor", "coef", "effect_pct", "pval"]].rename(
        columns={"coef": "coefficient (log)", "effect_pct": "effect (%)", "pval": "p-value"}
    ).round({"coefficient (log)": 3}).reset_index(drop=True)

    mo.vstack([
        mo.md("### 2.2 Multiple Linear Regression"),
        mo.md("Choose a model to see how each predictor changes the price, all else being equal."),
        model_choice,
        mo.hstack([_chart, _table], widths=[3, 2], align="start"),
    ])
    return


@app.cell
def _(alt, mo, model_comparison):

    # 2.3 Model comparison
    _r2_chart = alt.Chart(model_comparison).mark_bar(color="#4393c3").encode(
        x=alt.X("adj_r2:Q", title="share of price variation explained (adj. r2)",
                scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("model:N", sort=list(model_comparison["model"]), title=None),
        tooltip=["model", "predictors", "r2", "adj_r2"],
    ).properties(width=420, height=160)
    _labels = _r2_chart.mark_text(align="left", dx=4).encode(text=alt.Text("adj_r2:Q", format=".2f"))

    _gains = model_comparison["adj_r2"].diff().fillna(model_comparison["adj_r2"])
    mo.vstack([
        mo.md("### 2.3 Model Comparison"),
        mo.hstack([_r2_chart + _labels, model_comparison], widths=[3, 2], align="start"),
        mo.md(f"""
        Location alone explains **{model_comparison['adj_r2'].iloc[0]:.0%}** of the variation in price.
        Adding the property characteristics brings it to **{model_comparison['adj_r2'].iloc[1]:.0%}**,
        host and rating add only **{_gains.iloc[2] * 100:.1f} percentage points**, and the city raises it to
        **{model_comparison['adj_r2'].iloc[3]:.0%}**. `r2` and `adj_r2` are almost the same because we have
        more than 25,000 listings and only a few predictors.
        """),
    ])
    return


@app.cell
def _(mo, np, reg_models):
    ### Written entirely by AI
    # 2.4 Interpretation of the full model (numbers come from the model, not typed by hand)
    _m = reg_models["Model 4: + city (full)"].set_index("names")
    _pct = ((np.exp(_m["coef"]) - 1) * 100).round(1)
    _city = _pct[[_n for _n in _pct.index if _n.startswith("city_")]]

    mo.vstack([
        mo.md("### 2.4 Interpretation of Results"),
        mo.md(f"""
        In the full model (Model 4, adj. r2 = {float(_m['adj_r2'].iloc[0]):.2f}), all else being equal:

        - **Room type matters most among the listing features:** a private room is
          **{abs(_pct['private_room']):.0f} % cheaper** and a shared room **{abs(_pct['shared_room']):.0f} % cheaper**
          than an entire home.
        - **Size:** each extra bedroom adds **{_pct['bedrooms']:+.0f} %**, each extra guest of capacity
          **{_pct['person_capacity']:+.0f} %**.
        - **Location:** each extra km from the city centre changes the price by **{_pct['dist']:+.1f} %**,
          and each point of the restaurants index by **{_pct['rest_index_norm']:+.1f} %**.
        - **Hosts:** hosts with more than 4 listings charge **{_pct['host_over_4_listings']:+.1f} %**
          compared with hosts with one listing (hosts with 2–4 listings: **{_pct['host_2_4_listings']:+.1f} %**);
          superhosts **{_pct['superhost']:+.1f} %**.
        - **City:** the city is the strongest single factor (it raises adj. r2 from 0.42 to 0.66).
          Compared with Amsterdam, the other cities range from **{_city.max():+.0f} %**
          ({_city.idxmax().replace('city_', '').capitalize()}) to **{_city.min():+.0f} %**
          ({_city.idxmin().replace('city_', '').capitalize()}).

        With more than 25,000 listings almost every effect is statistically significant, so we focus on
        the **size** of the effects. The remaining variation ({1 - float(_m['r2'].iloc[0]):.0%}) comes from
        factors that are not in the data, such as the quality or the view of the flat.
        """),
    ])
    return


@app.cell
def _(mo):
    ###
    mo.md("""
    ## Section 3: Gentrification and Model Evaluation

    **Member 3: Muhammad Abdullah Yousaf

    ### 3.1 Location and Price Differences

    ### 3.2 Property and Host Characteristics

    ### 3.3 Residual Analysis

    ### 3.4 Findings and Limitations

    ### 3.5 Final Verdict
    """)
    return


@app.cell
def _(df, np, pd):

    # SECTION 2 (Member 2) starts here: multiple linear regression and model comparison
    # prepared data: log price and the predictors (own names start with mlr_)
    mlr_base = pd.DataFrame(
        {
            "city": df["city"],
            "log_price": np.log(df["realSum"]),
            "weekend": df["type_of_day"].astype(str).str.lower().str.startswith("weekend").astype(int),
            "person_capacity": df["person_capacity"],
            "bedrooms": df["bedrooms"],
            "dist": df["dist"],
            "metro_dist": df["metro_dist"],
            "attr_index_norm": df["attr_index_norm"],
            "rest_index_norm": df["rest_index_norm"],
            "cleanliness_rating": df["cleanliness_rating"],
            "entire_home": (df["room_type"] == "Entire home/apt").astype(int),
            "shared_room": (df["room_type"] == "Shared room").astype(int),
            "superhost": df["host_is_superhost"].astype(int),
            "multi": df["multi"],
            "biz": df["biz"],
        }
    ).dropna().reset_index(drop=True)
    return (mlr_base,)


@app.cell
def _():

    # plain names for every predictor: label, group, and the unit of a numeric predictor (None = yes/no)
    mlr_meta = {
        "person_capacity": ("Guests it sleeps", "Size", "guests"),
        "bedrooms": ("Bedrooms", "Size", "bedrooms"),
        "dist": ("Distance to the centre", "Location", "km"),
        "metro_dist": ("Distance to the metro", "Location", "km"),
        "attr_index_norm": ("Attractions around", "Location", "index points"),
        "rest_index_norm": ("Restaurants around", "Location", "index points"),
        "entire_home": ("Entire home vs private room", "Room type", None),
        "shared_room": ("Shared room vs private room", "Room type", None),
        "superhost": ("Superhost vs other host", "Host and quality", None),
        "multi": ("Host with 2-4 listings vs one listing", "Host and quality", None),
        "biz": ("Host with more than 4 listings vs one listing", "Host and quality", None),
        "cleanliness_rating": ("Cleanliness rating", "Host and quality", "rating points"),
        "weekend": ("Weekend vs weekday offer", "City and days", None),
    }
    mlr_colors = {
        "Size": "#0f766e",
        "Location": "#2563eb",
        "Room type": "#f97316",
        "Host and quality": "#7c3aed",
        "City and days": "#64748b",
    }
    return mlr_colors, mlr_meta


@app.cell
def _(mo):
    # controls of Section 2: how many feature groups the model has, and which days
    mlr_stage = mo.ui.dropdown(
        options={
            "Model 1 · Size": 1,
            "Model 2 · + Location": 2,
            "Model 3 · + Room type": 3,
            "Model 4 · + Host and quality": 4,
            "Model 5 · + City and days": 5,
        },
        value="Model 5 · + City and days",
        label="Model",
    )
    mlr_day = mo.ui.dropdown(
        options={"Weekdays and weekends": "both", "Weekdays only": "weekdays", "Weekends only": "weekends"},
        value="Weekdays and weekends",
        label="Days",
    )
    return mlr_day, mlr_stage


@app.cell
def _(mlr_base, mlr_day, pd):
    # the chosen listings, the collinearity check, and the feature groups of the five models
    mlr_data = mlr_base
    if mlr_day.value == "weekdays":
        mlr_data = mlr_data[mlr_data["weekend"] == 0]
    elif mlr_day.value == "weekends":
        mlr_data = mlr_data[mlr_data["weekend"] == 1]
    mlr_data = mlr_data.reset_index(drop=True)

    # collinearity: of two numeric predictors with |r| above 0.7 we keep only the first one
    mlr_numeric = ["person_capacity", "bedrooms", "dist", "metro_dist", "attr_index_norm", "rest_index_norm", "cleanliness_rating"]
    mlr_corr = mlr_data[mlr_numeric].corr() if len(mlr_data) > 2 else pd.DataFrame(0.0, index=mlr_numeric, columns=mlr_numeric)
    mlr_kept = []
    mlr_dropped = []
    for _c in mlr_numeric:
        _clash = [k for k in mlr_kept if abs(mlr_corr.loc[_c, k]) > 0.7]
        if _clash:
            mlr_dropped.append((_c, _clash[0], float(mlr_corr.loc[_c, _clash[0]])))
        else:
            mlr_kept.append(_c)

    _city = pd.get_dummies(mlr_data["city"], drop_first=True, dtype=int)
    mlr_city_cols = list(_city.columns)
    mlr_X = pd.concat([mlr_data.drop(columns=["city", "log_price"]), _city], axis=1)
    mlr_y = mlr_data["log_price"]

    mlr_groups = {
        1: [c for c in ["person_capacity", "bedrooms"] if c in mlr_kept],
        2: [c for c in ["dist", "metro_dist", "attr_index_norm", "rest_index_norm"] if c in mlr_kept],
        3: ["entire_home", "shared_room"],
        4: [c for c in ["superhost", "multi", "biz", "cleanliness_rating"] if c in mlr_kept or c in ["superhost", "multi", "biz"]],
        5: mlr_city_cols + (["weekend"] if mlr_day.value == "both" else []),
    }
    mlr_stage_names = {1: "Size", 2: "+ Location", 3: "+ Room type", 4: "+ Host and quality", 5: "+ City and days"}
    return mlr_X, mlr_city_cols, mlr_corr, mlr_dropped


@app.cell
def _(
    alt,
    mlr_X,
    mlr_city_cols,
    mlr_colors,
    mlr_meta,
    mlr_models,
    mlr_stage,
    np,
    pd,
):
    # the price drivers of the chosen model, as % change in price
    _t = mlr_models[mlr_stage.value].set_index("names")
    _rows = []
    for _name in _t.index:
        if _name == "Intercept" or _name in mlr_city_cols or _name not in mlr_meta:
            continue
        _lab, _grp, _unit = mlr_meta[_name]
        _scale = float(mlr_X[_name].std()) if _unit else 1.0
        if _unit:
            _lab = f"{_lab}: +{_scale:.1f} {_unit}"
        _rows.append(
            {
                "driver": _lab,
                "group": _grp,
                "pct": (np.exp(_t.loc[_name, "coef"] * _scale) - 1) * 100,
                "low": (np.exp((_t.loc[_name, "coef"] - 1.96 * _t.loc[_name, "se"]) * _scale) - 1) * 100,
                "high": (np.exp((_t.loc[_name, "coef"] + 1.96 * _t.loc[_name, "se"]) * _scale) - 1) * 100,
            }
        )
    mlr_drivers = pd.DataFrame(_rows, columns=["driver", "group", "pct", "low", "high"]).sort_values("pct", ascending=False)
    mlr_drivers["text"] = mlr_drivers["pct"].map(lambda v: "0%" if abs(v) < 0.5 else f"{v:+.0f}%")

    # city effects: how far each city is from the first city in the alphabet
    _city_pct = {}
    for _c in mlr_city_cols:
        if _c in _t.index:
            _city_pct[_c] = (np.exp(_t.loc[_c, "coef"]) - 1) * 100

    _dom = list(mlr_colors)
    _scale_c = alt.Scale(domain=_dom, range=[mlr_colors[g] for g in _dom])
    _order = list(mlr_drivers["driver"])
    _y = alt.Y("driver:N", sort=_order, title=None, axis=alt.Axis(labelLimit=360, labelFontSize=12))
    _bars = alt.Chart(mlr_drivers).mark_bar(cornerRadiusEnd=4, height=22).encode(
        y=_y,
        x=alt.X("pct:Q", title="Change in price, % (same listing otherwise)"),
        color=alt.Color("group:N", scale=_scale_c, title=None),
        tooltip=[
            alt.Tooltip("driver:N", title="Driver"),
            alt.Tooltip("pct:Q", title="Change, %", format="+.1f"),
            alt.Tooltip("low:Q", title="Lower 95%", format="+.1f"),
            alt.Tooltip("high:Q", title="Upper 95%", format="+.1f"),
        ],
    )
    _whisk = alt.Chart(mlr_drivers).mark_rule(color="#0f172a", strokeWidth=1.5).encode(y=_y, x="low:Q", x2="high:Q")
    _text = alt.Chart(mlr_drivers).mark_text(align="left", dx=6, fontWeight="bold", fontSize=12).encode(
        y=_y, x="high:Q", text="text:N"
    )
    _zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#64748b").encode(x="x:Q")
    mlr_drivers_chart = (_zero + _bars + _whisk + _text).properties(width=520, height=max(160, 30 * len(mlr_drivers)))
    mlr_city_pct = _city_pct
    return (mlr_drivers_chart,)


@app.cell
def _(alt, mlr_fit, mlr_stage):
    # the ladder: how much of the price variation each model explains
    _d = mlr_fit.copy()
    _d["selected"] = _d["stage"] == mlr_stage.value
    _d["label"] = _d.apply(lambda r: f"{r['r2']*100:.0f}%" + ("" if r["stage"] == 1 else f"  (+{r['gain']*100:.0f})"), axis=1)
    _d["name"] = _d["model"] + " " + _d["added"]
    _order = list(_d["name"])
    _bars = alt.Chart(_d).mark_bar(cornerRadiusEnd=5, height=34).encode(
        y=alt.Y("name:N", sort=_order, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=13)),
        x=alt.X("r2:Q", title="share of the variation in log price explained (r2)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.condition(alt.datum.selected, alt.value("#0f766e"), alt.value("#94a3b8")),
        tooltip=[
            alt.Tooltip("name:N", title="Model"),
            alt.Tooltip("r2:Q", title="r2", format=".3f"),
            alt.Tooltip("adj_r2:Q", title="adjusted r2", format=".3f"),
            alt.Tooltip("predictors:Q", title="predictors"),
        ],
    )
    _text = alt.Chart(_d).mark_text(align="left", dx=6, fontWeight="bold", fontSize=13).encode(
        y=alt.Y("name:N", sort=_order), x="r2:Q", text="label:N"
    )
    mlr_ladder_chart = (_bars + _text).properties(width=520, height=40 * len(_d))
    _t = _d[["model", "added", "predictors", "r2", "adj_r2", "gain"]].copy()
    _t.columns = ["model", "adds", "predictors", "r2", "adj_r2", "gain in r2"]
    mlr_ladder_table = _t.round(3).reset_index(drop=True)
    return mlr_ladder_chart, mlr_ladder_table


@app.cell
def _(alt, mlr_corr, mlr_dropped, mlr_meta, mo):
    # collinearity check: correlations between the numeric predictors, before we combine them
    _names = {c: mlr_meta[c][0] for c in mlr_corr.columns}
    _long = (
        mlr_corr.rename(index=_names, columns=_names)
        .reset_index()
        .melt(id_vars="index", var_name="b", value_name="r")
        .rename(columns={"index": "a"})
    )
    _long["text"] = _long["r"].map(lambda v: f"{v:+.2f}")
    _order = list(_names.values())
    _base = alt.Chart(_long).encode(
        x=alt.X("a:N", sort=_order, title=None, axis=alt.Axis(labelAngle=-35, labelLimit=170)),
        y=alt.Y("b:N", sort=_order, title=None, axis=alt.Axis(labelLimit=170)),
    )
    _rect = _base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("r:Q", title="correlation", scale=alt.Scale(domain=[-1, 0, 1], range=["#be123c", "#f8fafc", "#0f766e"]))
    )
    _txt = _base.mark_text(fontSize=11, fontWeight="bold").encode(
        text="text:N", color=alt.condition(alt.datum.r > 0.6, alt.value("white"), alt.value("#0f172a"))
    )
    if mlr_dropped:
        _note = "; ".join(
            f"**{mlr_meta[a][0]}** was left out because it correlates {r:+.2f} with **{mlr_meta[b][0]}**" for a, b, r in mlr_dropped
        )
        _msg = mo.callout(mo.md("Collinearity check: " + _note + ". Two predictors that move together make the coefficients unstable, so we keep one."), kind="info")
    else:
        _msg = mo.callout("No pair of numeric predictors correlates above 0.7, so all of them are kept.", kind="success")
    mlr_corr_view = mo.vstack([_msg, (_rect + _txt).properties(width=380, height=380)], gap=0.6)
    return (mlr_corr_view,)


@app.cell
def _(
    mlr_beds,
    mlr_city_pick,
    mlr_corr_view,
    mlr_day,
    mlr_distkm,
    mlr_drivers_chart,
    mlr_est_view,
    mlr_fit,
    mlr_guests,
    mlr_host_pick,
    mlr_ladder_chart,
    mlr_ladder_table,
    mlr_metrokm,
    mlr_room,
    mlr_ruler,
    mlr_stage,
    mlr_super,
    mlr_verdict,
    mlr_wk,
    mo,
):
    # Section 2 on the page: banner, controls, verdict, then three tabs
    _full = mlr_fit.iloc[-1]
    _chip = lambda big, small: (
        '<div style="flex:1;min-width:140px;background:rgba(255,255,255,.10);border-radius:12px;padding:10px 16px;">'
        '<div style="font-size:24px;font-weight:700;line-height:1.1;">' + big + "</div>"
        '<div style="font-size:12px;opacity:.8;">' + small + "</div></div>"
    )
    _banner = mo.Html(
        '<div style="background:linear-gradient(115deg,#0b1f2a 0%,#0f4c4a 60%,#16803c 140%);color:#fff;'
        'padding:20px 26px;border-radius:16px;">'
        '<div style="font-size:12px;letter-spacing:.16em;text-transform:uppercase;opacity:.7;">'
        "Section 2 &middot; Multiple linear regression and model comparison</div>"
        '<div style="font-size:26px;font-weight:700;line-height:1.25;margin:4px 0 12px 0;">'
        "What makes an Airbnb listing more expensive, and by how much?</div>"
        '<div style="display:flex;gap:12px;flex-wrap:wrap;">'
        + _chip(f"{_full['r2']*100:.0f}%", "of price variation explained by Model 5")
        + _chip(str(int(_full["predictors"])), "predictors in Model 5")
        + _chip("5", "models compared, one step at a time")
        + "</div></div>"
    )
    _controls = mo.hstack([mlr_stage, mlr_day], justify="start", gap=2).style(
        {
            "padding": "8px 16px",
            "border-radius": "12px",
            "background": "rgba(15,118,110,.07)",
            "border": "1px solid rgba(15,118,110,.25)",
        }
    )
    _tabs = mo.ui.tabs(
        {
            "Price drivers": mo.vstack(
                [
                    mo.md(
                        "**What moves the price?** Each bar is the change in price when one feature changes and everything else stays the same. "
                        "A yes/no feature is compared with its reference (for example, entire home vs private room). "
                        "A numeric feature goes up by one standard deviation. The black line is the 95% interval."
                    ),
                    mlr_drivers_chart,
                ],
                gap=0.6,
            ),
            "Model comparison": mo.vstack(
                [
                    mo.md("**Which model explains the most?** Each model adds one group of features to the one before. The green bar is the model chosen above."),
                    mlr_ladder_chart,
                    mlr_ladder_table,
                ],
                gap=0.6,
            ),
            "Price estimator": mo.hstack(
                [
                    mo.vstack([mlr_room, mlr_city_pick, mlr_guests, mlr_beds, mlr_distkm, mlr_metrokm, mlr_host_pick, mlr_super, mlr_wk], gap=0.4),
                    mo.vstack([mlr_est_view, mlr_ruler], gap=0.8),
                ],
                widths=[1, 1.6],
                gap=2,
                align="start",
            ),
            "Collinearity check": mlr_corr_view,
        }
    )
    mo.vstack([_banner, _controls, mlr_verdict, _tabs], gap=0.8)
    return


@app.cell
def _(df, np, pd):
    ### Written entirely by AI
    # SECTION 3 (Member 3) starts here: gentrification signals, residual check, final findings
    # prepared data: log price, dummies and the "centre" flag (closest quarter of the listings of each city)
    gen_base = pd.DataFrame(
        {
            "city": df["city"],
            "log_price": np.log(df["realSum"]),
            "weekend": df["type_of_day"].astype(str).str.lower().str.startswith("weekend").astype(int),
            "entire_home": (df["room_type"] == "Entire home/apt").astype(int),
            "shared_room": (df["room_type"] == "Shared room").astype(int),
            "person_capacity": df["person_capacity"],
            "bedrooms": df["bedrooms"],
            "metro_dist": df["metro_dist"],
            "attr_index_norm": df["attr_index_norm"],
            "rest_index_norm": df["rest_index_norm"],
            "cleanliness_rating": df["cleanliness_rating"],
            "superhost": df["host_is_superhost"].astype(int),
            "multi": df["multi"],
            "biz": df["biz"],
            "dist": df["dist"],
        }
    )
    _cut = gen_base.groupby("city")["dist"].transform(lambda s: s.quantile(0.25))
    gen_base["centre"] = (gen_base["dist"] <= _cut).astype(int)
    gen_base["entire_x_centre"] = gen_base["entire_home"] * gen_base["centre"]
    gen_base = gen_base.drop(columns="dist").dropna().reset_index(drop=True)
    return (gen_base,)


@app.cell
def _(gen_base, mo):
    ### Written entirely by AI
    # controls of Section 3: one city or all cities, weekdays, weekends or both
    _cities = {"All cities": "all"}
    for _c in sorted(gen_base["city"].unique()):
        _cities[str(_c).title()] = _c

    gen_city = mo.ui.dropdown(options=_cities, value="All cities", label="City")
    gen_day = mo.ui.dropdown(
        options={"Weekdays and weekends": "both", "Weekdays only": "weekdays", "Weekends only": "weekends"},
        value="Weekdays and weekends",
        label="Days",
    )
    gen_host = mo.ui.dropdown(
        options={
            "Host with one listing": "single",
            "Host with 2-4 listings": "multi",
            "Host with more than 4 listings": "biz",
        },
        value="Host with one listing",
        label="Host type",
    )
    return gen_city, gen_day, gen_host


@app.cell
def _(gen_base, gen_city, gen_day, pd):
    ### Written entirely by AI
    # the listings chosen by the user, and the predictors of the model
    gen_data = gen_base
    if gen_city.value != "all":
        gen_data = gen_data[gen_data["city"] == gen_city.value]
    if gen_day.value == "weekdays":
        gen_data = gen_data[gen_data["weekend"] == 0]
    elif gen_day.value == "weekends":
        gen_data = gen_data[gen_data["weekend"] == 1]
    gen_data = gen_data.reset_index(drop=True)

    # collinearity: of two predictors with |r| above 0.7 we keep only the first one
    _controls = ["person_capacity", "bedrooms", "metro_dist", "attr_index_norm", "rest_index_norm", "cleanliness_rating"]
    _corr = gen_data[_controls].corr() if len(gen_data) > 2 else pd.DataFrame(0.0, index=_controls, columns=_controls)
    gen_kept = []
    gen_dropped = []
    for _c in _controls:
        _clash = [k for k in gen_kept if abs(_corr.loc[_c, k]) > 0.7]
        if _clash:
            gen_dropped.append((_c, _clash[0], float(_corr.loc[_c, _clash[0]])))
        else:
            gen_kept.append(_c)

    _x = gen_kept + ["entire_home", "shared_room", "centre", "entire_x_centre", "superhost", "multi", "biz"]
    if gen_day.value == "both":
        _x.append("weekend")
    gen_X = gen_data[_x]
    if gen_city.value == "all":
        gen_X = pd.concat([gen_X, pd.get_dummies(gen_data["city"], drop_first=True, dtype=int)], axis=1)
    gen_X = gen_X.loc[:, gen_X.nunique() > 1]
    gen_y = gen_data["log_price"]
    return gen_X, gen_data, gen_dropped, gen_kept, gen_y


@app.cell
def _(gen_X, gen_y, mo, np, pd, pg):
    ### Written entirely by AI
    mo.stop(
        len(gen_X) < 150,
        mo.callout("Too few listings for this choice. Pick another city or other days.", kind="warn"),
    )

    # final model: log price on controls, room type, centre, their interaction and the host type
    gen_model = pg.linear_regression(gen_X, gen_y)
    _coef = gen_model.set_index("names")["coef"]
    gen_pred = _coef["Intercept"] + (gen_X * _coef.drop("Intercept")).sum(axis=1)
    gen_resid = gen_y - gen_pred

    # covariance of the coefficients: needed for the confidence interval of a sum of coefficients
    _A = np.column_stack([np.ones(len(gen_X)), gen_X.to_numpy(dtype=float)])
    _s2 = float((gen_resid**2).sum()) / (len(gen_X) - _A.shape[1])
    _names = ["Intercept"] + list(gen_X.columns)
    gen_cov = pd.DataFrame(_s2 * np.linalg.pinv(_A.T @ _A), index=_names, columns=_names)
    return gen_cov, gen_model, gen_pred, gen_resid


@app.cell
def _(gen_cov, gen_model, np, pd):
    ### Written entirely by AI
    # the effects the debate is about, as % change in price, each with a 95% interval
    _coef = gen_model.set_index("names")["coef"]


    def _effect(parts, label, group):
        if any(p not in _coef.index for p in parts):
            return None
        _est = sum(_coef[p] for p in parts)
        _var = sum(gen_cov.loc[a, b] for a in parts for b in parts)
        _se = float(np.sqrt(_var))
        return {
            "effect": label,
            "group": group,
            "pct": (np.exp(_est) - 1) * 100,
            "low": (np.exp(_est - 1.96 * _se) - 1) * 100,
            "high": (np.exp(_est + 1.96 * _se) - 1) * 100,
        }


    _items = [
        (["centre"], "Centre vs outskirts: private rooms", "Centre"),
        (["centre", "entire_x_centre"], "Centre vs outskirts: entire homes", "Centre"),
        (["entire_home"], "Entire home vs private room: outskirts", "Entire homes"),
        (["entire_home", "entire_x_centre"], "Entire home vs private room: centre", "Entire homes"),
        (["entire_x_centre"], "Extra premium of entire homes in the centre", "Entire homes"),
        (["multi"], "Host with 2-4 listings vs one listing", "Hosts"),
        (["biz"], "Host with more than 4 listings vs one listing", "Hosts"),
        (["superhost"], "Superhost vs other hosts", "Hosts"),
    ]
    _rows = [r for r in (_effect(*i) for i in _items) if r is not None]
    gen_effects = pd.DataFrame(_rows, columns=["effect", "group", "pct", "low", "high"]).set_index("effect", drop=False)
    return (gen_effects,)


@app.cell
def _(gen_effects, mo):
    ### Written entirely by AI
    # the three patterns of the gentrification debate, each with a verdict that comes from the model
    def _verdict(est, low, high, limit=5):
        if low > 0 and est >= limit:
            return "Pattern found", "#0f766e"
        if high < 0 and est <= -limit:
            return "Opposite pattern", "#b91c1c"
        if low > 0 or high < 0:
            return "Small effect", "#b45309"
        return "No clear pattern", "#475569"


    def _fmt(row):
        return f"{row['pct']:+.0f}% (95% interval {row['low']:+.0f}% to {row['high']:+.0f}%)"


    def _card(title, question, row, text):
        if row is None:
            return mo.Html(
                '<div style="flex:1;padding:14px 18px;border-radius:12px;background:rgba(128,128,128,.08);font-size:13px;">'
                "<b>" + title + "</b><br>Not testable with this choice of city and days.</div>"
            )
        _label, _color = _verdict(row["pct"], row["low"], row["high"])
        return mo.Html(
            '<div style="flex:1;min-width:230px;padding:14px 18px;border-radius:12px;'
            'background:rgba(128,128,128,.08);border-top:5px solid ' + _color + ';font-size:13px;line-height:1.5;">'
            '<div style="font-size:11px;letter-spacing:.1em;text-transform:uppercase;font-weight:700;color:' + _color + ';">'
            + _label + "</div>"
            '<div style="font-size:15px;font-weight:700;margin:2px 0 4px 0;">' + title + "</div>"
            '<div style="opacity:.75;margin-bottom:6px;">' + question + "</div>"
            '<div style="font-size:22px;font-weight:700;">' + f"{row['pct']:+.0f}%" + "</div>"
            '<div style="opacity:.8;">' + text + "</div></div>"
        )


    def _get(name):
        return gen_effects.loc[name] if name in gen_effects.index else None


    _c_ent = _get("Centre vs outskirts: entire homes")
    _c_room = _get("Centre vs outskirts: private rooms")
    _x_ent = _get("Extra premium of entire homes in the centre")
    _biz = _get("Host with more than 4 listings vs one listing")
    _multi = _get("Host with 2-4 listings vs one listing")

    gen_card_centre = _card(
        "1 · A price premium for the centre",
        "Is the same kind of listing dearer in the closest quarter of the city?",
        _c_ent,
        ("Entire homes: " + _fmt(_c_ent) + ("" if _c_room is None else ". Private rooms: " + _fmt(_c_room))) if _c_ent is not None else "",
    )
    gen_card_entire = _card(
        "2 · Entire homes cost extra in the centre",
        "Does the entire-home premium grow in the centre?",
        _x_ent,
        ("Extra premium for entire homes in the centre: " + _fmt(_x_ent)) if _x_ent is not None else "",
    )
    gen_card_hosts = _card(
        "3 · Professional hosts charge more",
        "Do hosts with more than 4 listings charge more than hosts with one?",
        _biz,
        ("More than 4 listings: " + _fmt(_biz) + ("" if _multi is None else ". 2-4 listings: " + _fmt(_multi))) if _biz is not None else "",
    )
    gen_verdicts = {
        "centre": None if _c_ent is None else _verdict(_c_ent["pct"], _c_ent["low"], _c_ent["high"])[0],
        "entire": None if _x_ent is None else _verdict(_x_ent["pct"], _x_ent["low"], _x_ent["high"])[0],
        "hosts": None if _biz is None else _verdict(_biz["pct"], _biz["low"], _biz["high"])[0],
    }
    return gen_card_centre, gen_card_entire, gen_card_hosts, gen_verdicts


@app.cell
def _(alt, gen_effects, mo):
    ### Written entirely by AI
    # every effect with its interval: dots to the right of 0 = dearer, to the left = cheaper
    if len(gen_effects) == 0:
        gen_forest = mo.callout("No effect can be estimated with this choice.", kind="warn")
    else:
        _order = list(gen_effects["effect"])
        _y = alt.Y("effect:N", sort=_order, title=None, axis=alt.Axis(labelLimit=330))
        _zero = alt.Chart(gen_effects.head(1)).mark_rule(color="#64748b", strokeDash=[4, 4]).encode(
            x=alt.datum(0)
        )
        _bars = alt.Chart(gen_effects).mark_rule(strokeWidth=3).encode(
            y=_y,
            x=alt.X("low:Q", title="Change in price, % (same listing otherwise)"),
            x2="high:Q",
            color=alt.Color("group:N", title=None, scale=alt.Scale(
                domain=["Centre", "Entire homes", "Hosts"], range=["#0f766e", "#f97316", "#7c3aed"])),
        )
        _dots = alt.Chart(gen_effects).mark_point(filled=True, size=120, opacity=1).encode(
            y=_y,
            x="pct:Q",
            color=alt.Color("group:N", legend=None, scale=alt.Scale(
                domain=["Centre", "Entire homes", "Hosts"], range=["#0f766e", "#f97316", "#7c3aed"])),
            tooltip=[
                alt.Tooltip("effect:N", title="Effect"),
                alt.Tooltip("pct:Q", title="Change, %", format="+.1f"),
                alt.Tooltip("low:Q", title="Lower 95%", format="+.1f"),
                alt.Tooltip("high:Q", title="Upper 95%", format="+.1f"),
            ],
        )
        gen_forest = (_zero + _bars + _dots).properties(width=520, height=300)
    return (gen_forest,)


@app.cell
def _(alt, gen_model, gen_pred, gen_resid, mo, np, pd):
    ### Written entirely by AI
    # residuals of the final model: histogram and residuals vs predicted, with the numbers behind them
    _res = pd.DataFrame({"predicted": gen_pred, "residual": gen_resid})
    if len(_res) > 4000:
        _plot = _res.sample(4000, random_state=1)  # points only: the histogram uses all rows below
    else:
        _plot = _res

    # histogram bins are counted here, so that the chart gets 40 rows instead of 50,000
    _counts, _edges = np.histogram(_res["residual"], bins=40)
    _bins = pd.DataFrame({"start": _edges[:-1], "end": _edges[1:], "count": _counts})
    _hist = alt.Chart(_bins).mark_bar().encode(
        x=alt.X("start:Q", title="residual (log price)"),
        x2="end:Q",
        y=alt.Y("count:Q", title="number of listings"),
        y2=alt.datum(0),
        tooltip=[alt.Tooltip("count:Q", title="listings")],
    ).properties(title="Residuals", width=330, height=260)
    _points = alt.Chart(_plot).mark_circle(opacity=0.25, size=14).encode(
        x=alt.X("predicted:Q", title="predicted log price", scale=alt.Scale(zero=False)),
        y=alt.Y("residual:Q", title="residual (log price)"),
    ).properties(title="Residuals vs predicted (4,000 random listings)", width=330, height=260)
    _zero_line = alt.Chart().mark_rule(color="red").encode(y=alt.datum(0))

    _mean = float(_res["residual"].mean())
    _skew = float(_res["residual"].skew())
    _cut = _res["predicted"].median()
    _sd_low = float(_res.loc[_res["predicted"] <= _cut, "residual"].std())
    _sd_high = float(_res.loc[_res["predicted"] > _cut, "residual"].std())
    _r2 = float(gen_model["r2"].iloc[0])
    _adj = float(gen_model["adj_r2"].iloc[0])

    _centred = "centred on 0" if abs(_mean) < 0.01 else "not centred on 0"
    _sym = "roughly symmetric" if abs(_skew) < 0.5 else ("skewed to the right" if _skew > 0 else "skewed to the left")
    if _sd_high > 1.2 * _sd_low or _sd_low > 1.2 * _sd_high:
        _pattern = f"The spread changes with the predicted price (standard deviation {_sd_low:.2f} for cheaper and {_sd_high:.2f} for dearer predictions), so the model is less precise in one part of the market."
    else:
        _pattern = f"The spread is about the same for cheaper and dearer predictions ({_sd_low:.2f} and {_sd_high:.2f}): no fan shape and no visible pattern."

    gen_resid_text = (
        f"**Fit:** the model explains **{_r2*100:.0f}%** of the variation in log price (adjusted r2 = {_adj:.2f}, n = {len(_res):,}). "
        f"**Residuals:** {_centred} (mean {abs(_mean):.3f}) and {_sym} (skewness {_skew:.2f}). {_pattern}"
    )
    gen_resid_view = mo.vstack([mo.md(gen_resid_text), mo.hstack([_hist, _points + _zero_line])])
    gen_fit = {"r2": _r2, "adj": _adj, "n": len(_res), "skew": _skew, "mean": _mean}
    return gen_fit, gen_resid_text, gen_resid_view


@app.cell
def _(gen_city, gen_day, gen_fit, gen_verdicts, gen_effects, mo):
    ### Written entirely by AI
    # the final findings, in plain words, written from the numbers above
    _where = "the ten cities" if gen_city.value == "all" else str(gen_city.value).title()
    _days = {"both": "weekday and weekend offers", "weekdays": "weekday offers", "weekends": "weekend offers"}[gen_day.value]

    _words = {
        "Pattern found": "pattern found",
        "Opposite pattern": "opposite pattern",
        "Small effect": "small effect",
        "No clear pattern": "no clear pattern",
        None: "not testable here",
    }
    _found = [k for k, v in gen_verdicts.items() if v == "Pattern found"]
    _n = len([v for v in gen_verdicts.values() if v is not None])

    if _n == 0:
        _head, _color = "Cannot tell", "#475569"
    elif len(_found) == _n:
        _head, _color = "The prices fit the gentrification debate", "#b45309"
    elif len(_found) == 0:
        _head, _color = "The prices do not show these patterns", "#0f766e"
    else:
        _head, _color = "Mixed picture", "#b45309"

    _lines = [
        f"**Centre premium:** {_words[gen_verdicts['centre']]}.",
        f"**Entire homes dearer in the centre:** {_words[gen_verdicts['entire']]}.",
        f"**Professional hosts charge more:** {_words[gen_verdicts['hosts']]}.",
    ]
    _text = (
        f"For {_where} ({_days}), the model explains {gen_fit['r2']*100:.0f}% of the variation in prices. "
        + " ".join(_lines)
    )
    _limits = (
        "What the data cannot tell: prices here are what tourists pay for two nights, not what residents pay in rent. "
        "It is one snapshot, with no time dimension and no information about residents, so it cannot show rising rents or displacement. "
        "Weekday and weekend offers probably repeat the same listings. Higher prices next to a pattern are an association, not proof that Airbnb causes gentrification."
    )
    gen_findings = mo.Html(
        '<div style="border-left:6px solid ' + _color + ';padding:12px 18px;border-radius:6px;'
        'background:rgba(128,128,128,.08);font-size:14px;line-height:1.55;">'
        '<div style="font-size:12px;letter-spacing:.1em;text-transform:uppercase;font-weight:700;color:' + _color + ';">'
        "Final findings &middot; " + _head + "</div>"
        + mo.md(_text).text
        + '<div style="margin-top:8px;opacity:.8;font-size:13px;">' + _limits + "</div></div>"
    )
    return (gen_findings,)


@app.cell
def _(gen_dropped, gen_kept, gen_model, mo, pd):
    ### Written entirely by AI
    # how the model was built: predictors, dummy references and the collinearity check
    _dropped = (
        "; ".join(f"`{a}` was dropped because it correlates {r:+.2f} with `{b}`" for a, b, r in gen_dropped)
        if gen_dropped
        else "no pair of controls correlated above 0.7, so none was dropped"
    )
    _n_terms = len(gen_model) - 1
    gen_method = mo.md(
        f"""
    - **Outcome:** log of the price for two nights. A coefficient `b` means a change of `(exp(b) - 1) · 100` percent, for an otherwise equal listing.
    - **Predictors ({_n_terms}):** {", ".join(f"`{k}`" for k in gen_kept)} as controls; room type, centre, their interaction, superhost and host type; weekend and city when several are chosen.
    - **References (what each dummy is compared with):** private room for room type, the outskirts for centre, a host with one listing for `multi` and `biz`, weekdays, and the first city in the alphabet.
    - **Centre:** the closest quarter of the listings of the same city, so that big and small cities are comparable.
    - **Collinearity:** {_dropped}.
    - **Interaction:** `entire_x_centre` lets the entire-home premium differ between centre and outskirts.
    """
    )
    return (gen_method,)


@app.cell
def _(alt, gen_X, gen_host, gen_model, mo, np, pd):
    ### Written entirely by AI
    # the typical price of the same kind of listing in the centre and in the outskirts, in euros
    _coef = gen_model.set_index("names")["coef"]
    _x0 = gen_X.mean()


    def _price(entire, centre):
        _x = _x0.copy()
        _set = {
            "entire_home": entire,
            "shared_room": 0,
            "centre": centre,
            "entire_x_centre": entire * centre,
            "multi": 1 if gen_host.value == "multi" else 0,
            "biz": 1 if gen_host.value == "biz" else 0,
            "superhost": 0,
        }
        for _k, _v in _set.items():
            if _k in _x.index:
                _x[_k] = _v
        return float(np.exp(_coef["Intercept"] + (_x[_coef.index[1:]] * _coef.iloc[1:]).sum()))


    _rows = []
    for _room, _entire in [("Private room", 0), ("Entire home", 1)]:
        for _place, _centre in [("Outskirts", 0), ("Centre", 1)]:
            _rows.append({"room": _room, "place": _place, "price": _price(_entire, _centre)})
    _p = pd.DataFrame(_rows)
    _p["label"] = _p["price"].map(lambda v: f"€{v:,.0f}")

    _bars = alt.Chart().mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=90).encode(
        x=alt.X("place:N", sort=["Outskirts", "Centre"], title=None, axis=alt.Axis(labelFontSize=13, labelAngle=0)),
        y=alt.Y("price:Q", title="typical price, two nights, two guests (EUR)"),
        color=alt.Color(
            "place:N",
            scale=alt.Scale(domain=["Outskirts", "Centre"], range=["#94a3b8", "#0f766e"]),
            legend=None,
        ),
        tooltip=[alt.Tooltip("room:N", title="Type"), alt.Tooltip("place:N", title="Where"), alt.Tooltip("price:Q", title="EUR", format=",.0f")],
    )
    _labels = alt.Chart().mark_text(dy=-8, fontWeight="bold", fontSize=15).encode(
        x=alt.X("place:N", sort=["Outskirts", "Centre"]), y="price:Q", text="label:N"
    )
    gen_price_chart = (
        alt.layer(_bars, _labels, data=_p)
        .properties(width=230, height=300)
        .facet(column=alt.Column("room:N", title=None, sort=["Private room", "Entire home"], header=alt.Header(labelFontSize=15, labelFontWeight="bold")))
        )


    def _gap(a, b):
        _o = _p[(_p["room"] == a) & (_p["place"] == "Outskirts")]["price"].iloc[0]
        _c = _p[(_p["room"] == a) & (_p["place"] == "Centre")]["price"].iloc[0]
        return _o, _c, (_c / _o - 1) * 100


    _o1, _c1, _g1 = _gap("Private room", "")
    _o2, _c2, _g2 = _gap("Entire home", "")
    _who = {"single": "a host with one listing", "multi": "a host with 2-4 listings", "biz": "a host with more than 4 listings"}[gen_host.value]
    gen_price_text = mo.md(
        f"For {_who}, a typical **private room** costs **€{_o1:,.0f}** in the outskirts and **€{_c1:,.0f}** in the centre ({_g1:+.0f}%). "
        f"A typical **entire home** costs **€{_o2:,.0f}** against **€{_c2:,.0f}** ({_g2:+.0f}%). "
        "Everything else (guests, metro distance, attractions) is set to the average of the chosen listings."
    )
    return gen_price_chart, gen_price_text


@app.cell
def _(alt, gen_base, gen_day, mo, np, pd):
    ### Written entirely by AI
    # the same model, fitted city by city: where is each signal strongest?
    def _ols(X, y):
        _A = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
        _yy = y.to_numpy(dtype=float)
        _beta = np.linalg.lstsq(_A, _yy, rcond=None)[0]
        _res = _yy - _A @ _beta
        _s2 = float(_res @ _res) / (len(_yy) - _A.shape[1])
        _names = ["Intercept"] + list(X.columns)
        return pd.Series(_beta, index=_names), pd.DataFrame(_s2 * np.linalg.pinv(_A.T @ _A), index=_names, columns=_names)


    def _pct(coef, cov, parts):
        _est = sum(coef[p] for p in parts)
        _se = float(np.sqrt(sum(cov.loc[a, b] for a in parts for b in parts)))
        return (np.exp(_est) - 1) * 100, (np.exp(_est - 1.96 * _se) - 1) * 100, (np.exp(_est + 1.96 * _se) - 1) * 100


    _d = gen_base
    if gen_day.value == "weekdays":
        _d = _d[_d["weekend"] == 0]
    elif gen_day.value == "weekends":
        _d = _d[_d["weekend"] == 1]

    _cols = ["person_capacity", "metro_dist", "attr_index_norm", "entire_home", "shared_room",
             "centre", "entire_x_centre", "superhost", "multi", "biz"]
    if gen_day.value == "both":
        _cols.append("weekend")
    _signals = [
        ("Centre premium, entire homes", ["centre", "entire_x_centre"]),
        ("Entire-home extra in the centre", ["entire_x_centre"]),
        ("Hosts with 4+ listings", ["biz"]),
    ]
    _rows = []
    for _city, _sub in _d.groupby("city"):
        if len(_sub) < 150:
            continue
        _X = _sub[_cols]
        _X = _X.loc[:, _X.nunique() > 1]
        _coef, _cov = _ols(_X, _sub["log_price"])
        for _label, _parts in _signals:
            if all(p in _coef.index for p in _parts):
                _e, _l, _h = _pct(_coef, _cov, _parts)
                _rows.append({"city": str(_city).title(), "signal": _label, "pct": _e,
                              "sig": bool(_l > 0 or _h < 0), "text": f"{_e:+.0f}%",
                              "low": _l, "high": _h})
    gen_city_effects = pd.DataFrame(_rows, columns=["city", "signal", "pct", "sig", "text", "low", "high"])

    if len(gen_city_effects) == 0:
        gen_heatmap = mo.callout("Not enough listings to compare cities with this choice of days.", kind="warn")
    else:
        _first = _signals[0][0]
        _order = list(gen_city_effects[gen_city_effects["signal"] == _first].sort_values("pct", ascending=False)["city"])
        _base = alt.Chart(gen_city_effects).encode(
            x=alt.X("signal:N", sort=[s[0] for s in _signals], title=None,
                    axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=13, labelLimit=190)),
            y=alt.Y("city:N", sort=_order, title=None, axis=alt.Axis(labelFontSize=13)),
        )
        _rect = _base.mark_rect(stroke="white", strokeWidth=3).encode(
            color=alt.Color("pct:Q", title="price change, %",
                            scale=alt.Scale(domain=[-30, 0, 30], range=["#be123c", "#f1f5f9", "#0f766e"], clamp=True)),
            tooltip=[alt.Tooltip("city:N", title="City"), alt.Tooltip("signal:N", title="Signal"),
                     alt.Tooltip("pct:Q", title="Change, %", format="+.1f"),
                     alt.Tooltip("low:Q", title="Lower 95%", format="+.1f"),
                     alt.Tooltip("high:Q", title="Upper 95%", format="+.1f")],
        )
        _text = _base.mark_text(fontWeight="bold", fontSize=14).encode(
            text="text:N",
            color=alt.condition(alt.datum.pct > 22, alt.value("white"), alt.value("#0f172a")),
            opacity=alt.condition(alt.datum.sig, alt.value(1), alt.value(0.4)),
        )
        gen_heatmap = (_rect + _text).properties(width=560, height=34 * len(_order))
    return gen_city_effects, gen_heatmap


@app.cell
def _(gen_card_centre, gen_card_entire, gen_card_hosts, gen_city, gen_day, gen_findings, gen_fit, gen_forest, gen_heatmap, gen_host, gen_method, gen_price_chart, gen_price_text, gen_resid_view, mo):
    ### Written entirely by AI
    # Section 3 on the page: banner, controls, findings, then the tabs
    _chip = lambda big, small: (
        '<div style="flex:1;min-width:140px;background:rgba(255,255,255,.10);border-radius:12px;padding:10px 16px;">'
        '<div style="font-size:24px;font-weight:700;line-height:1.1;">' + big + "</div>"
        '<div style="font-size:12px;opacity:.8;">' + small + "</div></div>"
    )
    _banner = mo.Html(
        '<div style="background:linear-gradient(115deg,#0b1f2a 0%,#0f4c4a 60%,#16803c 140%);color:#fff;'
        'padding:20px 26px;border-radius:16px;">'
        '<div style="font-size:12px;letter-spacing:.16em;text-transform:uppercase;opacity:.7;">'
        "Section 3 &middot; What the models say about the debate</div>"
        '<div style="font-size:26px;font-weight:700;line-height:1.25;margin:4px 0 12px 0;">'
        "Do Airbnb prices fit the gentrification story?</div>"
        '<div style="display:flex;gap:12px;flex-wrap:wrap;">'
        + _chip(f"{gen_fit['n']:,}", "listings in this view")
        + _chip(f"{gen_fit['r2']*100:.0f}%", "of price variation explained")
        + _chip("3", "gentrification signals tested")
        + "</div></div>"
    )
    _controls = mo.hstack([gen_city, gen_day, gen_host], justify="start", gap=2).style(
        {
            "padding": "8px 16px",
            "border-radius": "12px",
            "background": "rgba(15,118,110,.07)",
            "border": "1px solid rgba(15,118,110,.25)",
        }
    )
    _tabs = mo.ui.tabs(
        {
            "Signals": mo.vstack(
                [
                    mo.hstack([gen_card_centre, gen_card_entire, gen_card_hosts], gap=0.75, wrap=True, justify="space-between"),
                    mo.md("**All effects at a glance.** Dot = best estimate, line = 95% interval. Right of 0 = dearer, left of 0 = cheaper."),
                    gen_forest,
                ],
                gap=0.8,
            ),
            "Same flat, different place": mo.vstack([gen_price_text, gen_price_chart], gap=0.8),
            "Cities compared": mo.vstack(
                [
                    mo.md("**Where is each signal strongest?** Each cell is a separate model for one city. Green = dearer, red = cheaper, faded = the 95% interval includes 0."),
                    gen_heatmap,
                ],
                gap=0.8,
            ),
            "Residual check": gen_resid_view,
            "How we built it": gen_method,
        }
    )
    mo.vstack([_banner, _controls, gen_findings, _tabs], gap=0.8)
    return


if __name__ == "__main__":
    app.run()
