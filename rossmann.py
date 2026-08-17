import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import numpy as np
    import datetime
    import lightgbm as lgb
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    import shap

    return datetime, lgb, np, pl, plt, shap


@app.cell
def _(np, pl):
    store_to_analyze_in_particular = 3 #[1, ..., 1115]
    # ============================================================
    # 1. DATA LOADING
    # ============================================================
    train_raw = pl.read_csv("CSVData/train.csv", schema_overrides={"StateHoliday": pl.String})
    store_raw = pl.read_csv("CSVData/store.csv")

    # ============================================================
    # 2. DATA CLEANING (fixed starting point, not an experiment feature)
    # ============================================================
    TESTDAYS = 70

    def erase_holidays(df):
        """Remove closed days and data inconsistencies (Sales=0 despite Open=1)."""
        return (
            df
            .filter(pl.col("Open") != 0)
            .filter(pl.col('Sales') > 0)  # covers all Sales=0 anomalies despite Open=1
        )

    # ============================================================
    # 3. FEATURE FUNCTIONS (one per feature, freely combinable)
    # ============================================================

    def add_trend(df):
        """Linear time index per store to capture long-run trend."""
        return df.with_columns(
            pl.arange(0, pl.len()).over('Store').alias('t')
        )

    def add_seasonality(df):
        """Cyclic sin/cos encoding of month to capture annual seasonality."""
        return df.with_columns([
            (2 * np.pi * pl.col('Date').dt.month() / 12).sin().alias('sin_month'),
            (2 * np.pi * pl.col('Date').dt.month() / 12).cos().alias('cos_month'),
        ])

    def add_dayofweek(df):
        """One-Hot encoding of day of week, one category dropped (Dummy Variable Trap)."""
        return df.to_dummies(columns=['DayOfWeek'], drop_first=True)

    def add_state_holiday(df):
        """One-Hot encoding of state holiday type, one category dropped as reference."""
        return df.to_dummies(columns=['StateHoliday'], drop_first=True)

    def add_store_dummies(df):
        """One-Hot encoding of Store ID for OLS (one category dropped as reference)."""
        return df.to_dummies(columns=['Store'], drop_first=True)

    def add_store_metadata(df):
        """Join store-level metadata: type, assortment, competition distance, Promo2."""
        storetype_map = {'a': 0, 'b': 1, 'c': 2, 'd': 3}
        assortment_map = {'a': 0, 'b': 1, 'c': 2}
        return (
            df.join(
                store_raw.select(['Store', 'StoreType', 'Assortment',
                                 'CompetitionDistance', 'Promo2']),
                on='Store', how='left'
            )
            .with_columns([
                pl.col('CompetitionDistance').log1p().alias('log_competition_dist'),
                pl.col('StoreType').replace(storetype_map).cast(pl.Int8),
                pl.col('Assortment').replace(assortment_map).cast(pl.Int8),
            ])
        )

    def add_promo2_active(df):
        """
        Binary feature: is Promo2 currently active for this store in this month?
        More informative than the static Promo2 flag from store metadata.
        """
        month_map = {
            1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun',
            7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'
        }

        # Join PromoInterval from store metadata
        df = df.join(
            store_raw.select(['Store', 'Promo2', 'PromoInterval']),
            on='Store', how='left'
        )

        # Check if current month is in the store's PromoInterval
        return df.with_columns([
            pl.struct(['Date', 'Promo2', 'PromoInterval'])
            .map_elements(lambda x:
                1 if (
                    x['Promo2'] == 1 and
                    month_map[x['Date'].month] in (x['PromoInterval'] or '')
                ) else 0,
                return_dtype=pl.Int8
            ).alias('is_promo2_active')
        ]).drop(['Promo2', 'PromoInterval'])

    # ============================================================
    # 4. PIPELINE: combine feature functions
    # ============================================================

    def build_features(df, feature_fns):
        """
        Apply a list of feature functions sequentially to a DataFrame.
        Each function has signature: df -> df
        """
        df = df.with_columns(pl.col('Date').str.to_date('%Y-%m-%d')).sort(['Store', 'Date'])
        for fn in feature_fns:
            df = fn(df)
        return df

    return (
        TESTDAYS,
        add_dayofweek,
        add_promo2_active,
        add_seasonality,
        add_state_holiday,
        add_store_dummies,
        add_store_metadata,
        add_trend,
        build_features,
        erase_holidays,
        store_to_analyze_in_particular,
        train_raw,
    )


@app.cell
def _(datetime, np, pl):

    # ============================================================
    # 5. TRAIN / TEST / METRICS IN ONE CALL
    # ============================================================

    def train_test_lgbm(df, target_col='Sales', drop_cols=None, test_days=70,
                        log_transform=False, categorical_cols=None, num_leaves=31):
        """
        Full workflow: temporal split, LightGBM fit, prediction, metrics.
        Returns (model, metrics_dict, feature_names).
        """
        import lightgbm as lgb

        if drop_cols is None:
            drop_cols = ['Sales', 'Date', 'Customers', 'Open']
        if categorical_cols is None:
            categorical_cols = []

        max_date = df.select(pl.col('Date').max()).item()
        cutoff_date = max_date - datetime.timedelta(days=test_days)

        train_mask = df['Date'] <= cutoff_date
        test_mask = df['Date'] > cutoff_date

        y_col = df[target_col]
        feature_cols = [c for c in df.columns if c not in drop_cols]

        X_train = df.filter(train_mask).select(feature_cols).to_numpy()
        X_test = df.filter(test_mask).select(feature_cols).to_numpy()
        y_train = y_col.filter(train_mask).to_numpy()
        y_test = y_col.filter(test_mask).to_numpy()

        if log_transform:
            y_train = np.log(y_train)

        cat_indices = [feature_cols.index(c) for c in categorical_cols if c in feature_cols]

        model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=num_leaves,
            random_state=42
        )
        model.fit(X_train, y_train, categorical_feature=cat_indices)

        y_pred = model.predict(X_test)
        if log_transform:
            y_pred = np.exp(y_pred)

        # Metrics always on original scale
        rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
        mae = np.mean(np.abs(y_test - y_pred))
        rmspe = np.sqrt(np.mean(((y_test - y_pred) / y_test) ** 2))

        metrics = {'rmse': rmse, 'mae': mae, 'rmspe': rmspe, 'n_features': X_train.shape[1]}

        return model, metrics, feature_cols

    def train_test_OLS(df, target_col='Sales', drop_cols=None, test_days=70, log_transform=False):
        """
        Full workflow: temporal split, OLS fit (lstsq), prediction, metrics.
        Returns (beta_hat, metrics_dict, feature_names).
        """
        if drop_cols is None:
            drop_cols = ['Sales', 'Date', 'Customers', 'Open']

        max_date = df.select(pl.col('Date').max()).item()
        cutoff_date = max_date - datetime.timedelta(days=test_days)

        train_mask = df['Date'] <= cutoff_date
        test_mask = df['Date'] > cutoff_date

        y_col = df[target_col]
        feature_cols = [c for c in df.columns if c not in drop_cols]
        X_all = df.select(feature_cols)

        X_train = X_all.filter(train_mask).to_numpy()
        X_test = X_all.filter(test_mask).to_numpy()
        y_train = y_col.filter(train_mask).to_numpy()
        y_test = y_col.filter(test_mask).to_numpy()

        if log_transform:
            y_train = np.log(y_train)

        # Add intercept column
        X_train = np.column_stack([np.ones(X_train.shape[0]), X_train])
        X_test = np.column_stack([np.ones(X_test.shape[0]), X_test])

        # Fit
        beta_hat, _, rank, _ = np.linalg.lstsq(X_train, y_train, rcond=None)

        # Predict
        y_pred = X_test @ beta_hat

        if log_transform:
            y_pred = np.exp(y_pred)

        # Metrics always on original scale
        rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
        mae = np.mean(np.abs(y_test - y_pred))
        rmspe = np.sqrt(np.mean(((y_test - y_pred) / y_test) ** 2))

        metrics = {
            'rmse': rmse,
            'mae': mae,
            'rmspe': rmspe,
            'rank': rank,
            'n_features': X_train.shape[1],
        }

        feature_names = ['Intercept'] + feature_cols

        return beta_hat, metrics, feature_names

    return train_test_OLS, train_test_lgbm


@app.cell
def _(
    TESTDAYS,
    add_dayofweek,
    add_promo2_active,
    add_seasonality,
    add_state_holiday,
    add_store_dummies,
    add_store_metadata,
    add_trend,
    build_features,
    datetime,
    erase_holidays,
    np,
    pl,
    train_raw,
    train_test_OLS,
    train_test_lgbm,
):
    # ============================================================
    # 6. NAIVE BASELINE (store mean) FOR COMPARISON
    # ============================================================

    def naive_baseline_rmspe(df):
        """Store-individual training mean as prediction — the minimum bar any model must clear."""
        base = df.with_columns(pl.col('Date').str.to_date('%Y-%m-%d'))
        max_date = base.select(pl.col('Date').max()).item()
        cutoff_date = max_date - datetime.timedelta(days=TESTDAYS)

        store_train_means = (
            base.filter(pl.col('Date') <= cutoff_date)
            .group_by('Store')
            .agg(pl.col('Sales').mean().alias('naive_pred'))
        )

        test_with_naive = (
            base.filter(pl.col('Date') > cutoff_date)
            .join(store_train_means, on='Store', how='left')
        )

        y_true = test_with_naive['Sales'].to_numpy()
        y_naive = test_with_naive['naive_pred'].to_numpy()

        return np.sqrt(np.mean(((y_true - y_naive) / y_true) ** 2))

    # ============================================================
    # 7. EXPERIMENTS: one call per feature combination
    # ============================================================

    # Build feature sets
    df_v1 = build_features(train_raw,
        [erase_holidays, add_trend, add_seasonality, add_dayofweek,
         add_state_holiday, add_store_dummies])

    df_lgbm = build_features(train_raw,
        [erase_holidays, add_trend, add_seasonality, add_dayofweek,
         add_state_holiday, add_store_metadata, add_promo2_active])

    # Train models
    beta_ols, metrics_ols, names_ols = train_test_OLS(df_v1)
    beta_ols_log, metrics_ols_log, _ = train_test_OLS(df_v1, log_transform=True)
    model_lgbm, metrics_lgbm, _ = train_test_lgbm(df_lgbm, categorical_cols=['Store'], log_transform=True)
    rmspe_naive = naive_baseline_rmspe(erase_holidays(train_raw))

    # Results
    print(f"Naive Baseline:  {rmspe_naive:.4f}")
    print(f"OLS:             {metrics_ols['rmspe']:.4f}")
    print(f"OLS + Log:       {metrics_ols_log['rmspe']:.4f}")
    print(f"LightGBM:        {metrics_lgbm['rmspe']:.4f}")

    # OLS coefficients (non-store features)
    beta_df = pl.DataFrame({
        'feature': names_ols,
        'beta': beta_ols
    })
    print("\nOLS Coefficients (excl. store dummies):")
    print(beta_df.filter(~pl.col('feature').str.starts_with('Store_')).sort('beta', descending=True))
    return (
        df_lgbm,
        metrics_lgbm,
        metrics_ols,
        metrics_ols_log,
        model_lgbm,
        rmspe_naive,
    )


@app.cell
def _(datetime, df_lgbm, lgb, np, pl, plt):

    def grid_search_num_leaves(df, num_leaves_values, target_col='Sales',
                                drop_cols=None, test_days=70, categorical_cols=None):
        """Grid search over num_leaves, tracking train and test RMSPE."""
        if drop_cols is None:
            drop_cols = ['Sales', 'Date', 'Customers', 'Open']
        if categorical_cols is None:
            categorical_cols = []

        max_date = df.select(pl.col('Date').max()).item()
        cutoff_date = max_date - datetime.timedelta(days=test_days)

        feature_cols = [c for c in df.columns if c not in drop_cols]
        cat_indices = [feature_cols.index(c) for c in categorical_cols if c in feature_cols]

        X_train = df.filter(df['Date'] <= cutoff_date).select(feature_cols).to_numpy()
        X_test  = df.filter(df['Date'] > cutoff_date).select(feature_cols).to_numpy()
        y_train_raw = df.filter(df['Date'] <= cutoff_date)[target_col].to_numpy()
        y_test_raw  = df.filter(df['Date'] > cutoff_date)[target_col].to_numpy()
        y_train = np.log(y_train_raw)

        results = []

        for nl in num_leaves_values:
            model = lgb.LGBMRegressor(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=nl,
                min_child_samples=50,
                random_state=42,
                verbose=-1
            )
            model.fit(X_train, y_train, categorical_feature=cat_indices)

            y_pred_train = np.exp(model.predict(X_train))
            rmspe_train = np.sqrt(np.mean(((y_train_raw - y_pred_train) / y_train_raw) ** 2))

            y_pred_test = np.exp(model.predict(X_test))
            rmspe_test = np.sqrt(np.mean(((y_test_raw - y_pred_test) / y_test_raw) ** 2))

            results.append({
                'num_leaves': nl,
                'rmspe_train': rmspe_train,
                'rmspe_test': rmspe_test
            })

        return results

    # ============================================================
    # HYPERPARAMETER TUNING: Two-Stage Grid Search
    # ============================================================

    # Stage 1: Coarse search (powers of 2)
    coarse_results = grid_search_num_leaves(
        df_lgbm,
        num_leaves_values=[8, 15, 31, 63, 127, 255],
        categorical_cols=['Store', 'StoreType', 'Assortment']
    )

    # Stage 2: Fine search around optimum (31–63)
    fine_results = grid_search_num_leaves(
        df_lgbm,
        num_leaves_values=[31, 38, 45, 52, 59, 63],
        categorical_cols=['Store', 'StoreType', 'Assortment']
    )

    # Plot both stages side by side
    fig_grid, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Stage 1
    nl_coarse = [r['num_leaves'] for r in coarse_results]
    ax1.plot(nl_coarse, [r['rmspe_train'] for r in coarse_results],
             marker='o', label='Train RMSPE', color='#4c9be8')
    ax1.plot(nl_coarse, [r['rmspe_test'] for r in coarse_results],
             marker='o', label='Test RMSPE', color='#e87c4c')
    ax1.axvline(x=31, color='white', linestyle='--', alpha=0.6, label='Optimum (31)')
    ax1.set_title('Stage 1: Coarse Search', fontsize=12)
    ax1.set_xlabel('num_leaves')
    ax1.set_ylabel('RMSPE')
    ax1.set_xscale('log', base=2)
    ax1.legend()

    # Stage 2
    nl_fine = [r['num_leaves'] for r in fine_results]
    ax2.plot(nl_fine, [r['rmspe_train'] for r in fine_results],
             marker='o', label='Train RMSPE', color='#4c9be8')
    ax2.plot(nl_fine, [r['rmspe_test'] for r in fine_results],
             marker='o', label='Test RMSPE', color='#e87c4c')
    ax2.axvline(x=45, color='white', linestyle='--', alpha=0.6, label='Optimum (45)')
    ax2.set_title('Stage 2: Fine Search (31–63)', fontsize=12)
    ax2.set_xlabel('num_leaves')
    ax2.set_ylabel('RMSPE')
    ax2.legend()

    plt.suptitle('Two-Stage Hyperparameter Tuning: num_leaves', fontsize=13)
    plt.tight_layout()
    fig_grid
    return


@app.cell
def _(
    TESTDAYS,
    datetime,
    df_lgbm,
    model_lgbm,
    np,
    pl,
    store_to_analyze_in_particular,
):
    # Extract predictions for visualisation
    drop_cols = ['Sales', 'Date', 'Customers', 'Open']
    feature_cols = [c for c in df_lgbm.columns if c not in drop_cols]

    max_date = df_lgbm.select(pl.col('Date').max()).item()
    cutoff_date = max_date - datetime.timedelta(days=TESTDAYS)

    test_df = df_lgbm.filter(pl.col('Date') > cutoff_date)
    X_test = test_df.select(feature_cols).to_numpy()
    y_test = test_df['Sales'].to_numpy()
    y_pred = np.exp(model_lgbm.predict(X_test))

    # Isolate Store to anaylze in particular for Plot 2
    store_idx = test_df['Store'].to_list()
    dates_store_to_analyze = test_df.filter(pl.col('Store') == store_to_analyze_in_particular)['Date'].to_list()
    y_test_store_to_analyze = y_test[[i for i, s in enumerate(store_idx) if s == store_to_analyze_in_particular]]
    y_pred_store_to_analyze = y_pred[[i for i, s in enumerate(store_idx) if s == store_to_analyze_in_particular]]
    return (
        X_test,
        dates_store_to_analyze,
        feature_cols,
        y_pred_store_to_analyze,
        y_test_store_to_analyze,
    )


@app.cell
def _(
    X_test,
    dates_store_to_analyze,
    feature_cols,
    metrics_lgbm,
    metrics_ols,
    metrics_ols_log,
    model_lgbm,
    np,
    pl,
    plt,
    rmspe_naive,
    shap,
    y_pred_store_to_analyze,
    y_test_store_to_analyze,
):
    fig, axes = plt.subplots(3, 1, figsize=(12, 14))

    # ============================================================
    # Plot 1: Model Comparison
    # ============================================================
    models = ['Naive\nBaseline', 'OLS', 'OLS\n+ Log', 'LightGBM\n+ Meta']
    rmspes = [rmspe_naive, metrics_ols['rmspe'], metrics_ols_log['rmspe'], metrics_lgbm['rmspe']]
    colors = ['#c0392b', '#e67e22', '#f1c40f', '#27ae60']

    bars = axes[0].bar(models, rmspes, color=colors, alpha=0.9, width=0.5)
    axes[0].set_title('Model Comparison: RMSPE', fontsize=13)
    axes[0].set_ylabel('RMSPE')
    axes[0].set_ylim(0, max(rmspes) * 1.2)

    for bar, val in zip(bars, rmspes):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # ============================================================
    # Plot 2: Prediction vs. Reality (Store 1)
    # ============================================================
    axes[1].plot(dates_store_to_analyze, y_test_store_to_analyze, label='Actual Sales',
                 color='#4c9be8', linewidth=1.5)
    axes[1].plot(dates_store_to_analyze, y_pred_store_to_analyze, label='LightGBM Prediction',
                 color='#e87c4c', linewidth=1.5, linestyle='--')
    axes[1].set_title('Prediction vs. Reality – Store 1 (Test Set, 70 days)', fontsize=13)
    axes[1].set_ylabel('Sales (€)')
    axes[1].legend()
    axes[1].tick_params(axis='x', rotation=45)

    # ============================================================
    # Plot 3: SHAP Feature Importance (Top 10)
    # ============================================================
    explainer = shap.TreeExplainer(model_lgbm)
    shap_values = explainer.shap_values(X_test[:2000])

    # Manually extract mean absolute SHAP values per feature
    shap_mean = np.abs(shap_values).mean(axis=0)
    shap_df = pl.DataFrame({
        'feature': feature_cols,
        'shap': shap_mean
    }).sort('shap', descending=True).head(10)  # Top 10 only

    axes[2].barh(
        shap_df['feature'].to_list()[::-1],
        shap_df['shap'].to_list()[::-1],
        color='#4c9be8', alpha=0.85
    )
    axes[2].set_title('Feature Importance – Mean |SHAP Value| (Top 10)', fontsize=13)
    axes[2].set_xlabel('Mean |SHAP Value|')

    plt.tight_layout(pad=3.0)
    fig
    return


if __name__ == "__main__":
    app.run()
