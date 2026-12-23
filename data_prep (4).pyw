# src/mmm_pipeline/data_prep.py
from typing import Any, Dict, Optional
import os
import tempfile
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import base64
from io import BytesIO
# from statsmodels.tsa.seasonal import seasonal_decompose
# from statsmodels.stats.outliers_influence import variance_inflation_factor

import boto3

from job_framework.mmm_pipeline.base import PipelineStep, StepResult, get_logger


class DataPrepStep(PipelineStep):
    """
    Data preparation step for MMM pipeline.

    Expected config keys:
      - sql_path: path to local SQL file (string)
      - s3_unload_path: optional S3 prefix where SQL reader unloads results (string)
      - sql_creds: optional connection params passed to SQL reader (dict) OR
                   you can inject a `reader` object when testing
      - mapping_xlsx: path to the excel mapping file (local path string)
      - output_s3: destination parquet path e.g. s3://bucket/path/train_v4.parquet
      - min_calendar_year: integer, default 2023
    """

    def __init__(self, config: Dict[str, Any], reader: Optional[Any] = None):
        super().__init__(config)
        # allow injection of a SQL reader for easier testing
        self._reader = None
        # self.s3_client = boto3.client("s3")
        self.logger = get_logger(self.__class__.__name__)
        self.logger.info("Starting DataPrepStep")
        self.sql_path = self._get_config("sql_path", None)
        self.data_path = self._get_config("data_path")
        # self.ota_data_path = self._get_config("ota_data_path")
        # self.macro_data_path = self._get_config("macro_data_path")
        # self.macro_sheet_name = self._get_config("macro_sheet_name")
        self.s3_unload_path = self._get_config("s3_unload_path", None)
        self.sql_creds = self._get_config("sql_creds", None)
        # self.mapping_xlsx = self._get_config("mapping_xlsx", "./raw_data/China_Media_Data_Summary_revised.xlsm")
        self.output_s3 = self._get_config("output_s3")
        self.min_calendar_year = int(self._get_config("min_calendar_year", 2022)) # min_calendar_year
        self.perform_eda = self._get_config("perform_eda", default = False)
        self.date_col = self._get_config("date_col")
        self.sales_col = self._get_config("sales_col")
        self.comp_col = self._get_config("comp_col")
        self.channels = self._get_config("channels")
        self.controls = self._get_config("controls")
        self.s3_client = boto3.client('s3')
        self.comparable = "Comparable"
        self.non_comparable = "Non_Comparable"

        self.plots_b64 = {}

        # self.data = pd.read_csv(self.data_path)
        # self.data[self.date_col] = pd.to_datetime(self.data[self.date_col])
        # self.data = self.data[self.data[self.date_col].dt.year>=2022]

        # self.ota_data = pd.read_csv(self.ota_data_path)
        # self.ota_data['Week_Start'] = pd.to_datetime(self.ota_data['Week_Start'])

        # self.search_data = pd.read_excel(self.macro_data_path, sheet_name = self.macro_sheet_name)
        # self.search_data['Week_Start'] = pd.to_datetime(self.search_data['Week'])
        # self.search_data = self.search_data.drop(columns = 'Week')
        
        

    @classmethod
    def from_config(cls, config: Dict[str, Any]):
        return cls(config)

    # ----- helpers (small, testable) -----
    def _get_config(self, key: str, default=None):
        return self.config.get(key, default)

    def _run_sql_reader(self, sql_path: str, s3_unload_path: Optional[str], sql_creds: Optional[Dict[str, Any]]):
        """
        Uses an injected reader if provided; otherwise attempts to instantiate
        a SQLReader available in the environment.
        The reader is expected to expose read() -> pd.DataFrame
        """
        if self._reader:
            self.logger.info("Using injected SQL reader")
            return self._reader.read()

        # Try to import SQLReader from the typical module where it lives.
        try:
            # If you have a custom SQLReader in your project, adjust import path accordingly.
            
                from job_framework.mmm_pipeline.readers import SQLReader  # noqa: E402
        except Exception:
            # Try an alternative import path; if missing, raise with helpful message
            try:
                from job_framework.mmm_pipeline.readers import SQLReader

                # from your_project.sql_reader import SQLReader  # noqa: E402
            except Exception as exc:
                raise ImportError(
                    "SQLReader class not found on PYTHONPATH. "
                    "Inject a reader when testing or add the SQLReader to the container. "
                    "Original error: " + str(exc)
                )

        reader = SQLReader(sql_path=self.sql_path, s3_unload_path=self.s3_unload_path, sql_creds=self.sql_creds)
        return reader.read()


    def _write_parquet_to_s3(self, df: pd.DataFrame, s3_path: str) -> None:
        """
        Writes DataFrame to a temporary parquet file and uploads to s3://bucket/key
        """
        # parse s3 path
        if not s3_path.startswith("s3://"):
            # try local write
            self.logger.info("Writing parquet to local path: %s", s3_path)
            df.to_parquet(s3_path, index=False)
            return

        # write locally then upload
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            tmp_local = tmp.name
        try:
            self.logger.info("Writing temporary parquet to %s", tmp_local)
            df.to_parquet(tmp_local, index=False)
            s3_no_prefix = s3_path.replace("s3://", "")
            bucket, key = s3_no_prefix.split("/", 1)
            self.logger.info("Uploading to s3 bucket=%s key=%s", bucket, key)
            self.s3_client.upload_file(tmp_local, bucket, key)
        finally:
            try:
                os.remove(tmp_local)
            except Exception:
                pass

    def _save_plot(self, name):
        """Internal helper to capture plots for HTML embedding."""
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        self.plots_b64[name] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()

    # --- 1. SEGMENTED HEALTH & BALANCE ---
    def run_health_audit(self)-> pd.Series:
        print("Auditing Data Integrity & Dimension Balance...")
        
        audit = {
            "Total Observations": len(self.data),
            "Weeks Covered": self.data[self.date_col].nunique(),
            "Comp Split (1)": f"{(self.data[self.comp_col] == self.comparable).mean():.1%}",
            "Non-Comp Split (0)": f"{(self.data[self.comp_col] == self.non_comparable).mean():.1%}",
            "Missing Values": self.data.isnull().sum().sum(),
            "Zero Spend %": (self.data[self.channels] == 0).mean().mean() * 100
        }
        return pd.Series(audit)

    # --- 2. DIMENSIONAL REVENUE TRENDS ---
    def plot_revenue_segments(self):
        print("Visualizing Dimensional Revenue Trends...")
        plt.figure(figsize=(16, 6))
        sns.lineplot(data=self.data, x=self.date_col, y=self.sales_col, hue=self.comp_col, palette='viridis', lw=2)
        
        # Holiday Overlay on Top
        holiday_cols = [c for c in self.controls if 'hldy_' in c]
        h_mask = self.data[holiday_cols].max(axis=1) == 1
        plt.scatter(self.data.loc[h_mask, self.date_col], self.data.loc[h_mask, self.sales_col], 
                    color='red', marker='x', s=20, alpha=0.5, label='Holiday Marker')
        
        plt.title("Revenue Evolution: Comparable vs. Non-Comparable Segments", fontsize=16)
        plt.legend(title="Comp Flag", loc='upper left')
        self._save_plot("revenue_trend")


    # --- 3. SEGMENTED MEDIA CORRELATIONS ---
    def plot_segmented_correlations(self):
        print("Calculating Efficiency Differentials...")
        fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharey=True)
        
        titles = {1: "Comparable (Mature)", 0: "Non-Comparable (New/Shifting)"}
        colors = {1: "crest", 0: "flare"}
        
        for i, val in enumerate(["Non_Comparable", "Comparable"]):
            seg_data = self.data[self.data[self.comp_col] == val]
            corr = seg_data[self.channels + [self.sales_col]].corr()[self.sales_col].drop(self.sales_col).sort_values()
            
            sns.barplot(x=corr.values, y=corr.index, ax=axes[i], palette=colors[i])
            axes[i].set_title(f"Media-Sales Correlation: {titles[i]}", fontsize=14)
            axes[i].axvline(0, color='black', lw=0.8)
        
        plt.tight_layout()
        self._save_plot("segmented_corr")

    # --- 4. SPEND DISTRIBUTION (BOXENPLOTS) ---
    def plot_spend_boxen(self):
        print("Generating Spend Distribution Profiles...")
        melted = self.data.melt(id_vars=[self.comp_col], value_vars=self.channels)
        plt.figure(figsize=(12, 10))
        sns.boxenplot(data=melted, x='value', y='variable', hue=self.comp_col, palette="Set2")
        plt.xscale('log')
        plt.title("Media Spend Concentration: Comp vs Non-Comp (Log Scale)", fontsize=16)
        plt.xlabel("Weekly Spend Volume")
        self._save_plot("spend_dist")

    # --- 5. EXCEL AUDIT EXPORT ---
    def export_to_excel(self, filename="MMM_Detailed_Audit.xlsx"):
        # filepath = os.path.join(self.output_s3, filename)
        filepath = "s3://cde-pci-train/citizen_data/transient/advanced_analytics/lokesh/MMM_US/Data_pipeline/mmm_framework/data_prep/dry_run/op/MMM_Detailed_Audit.xlsx"
        print(f"Exporting data-driven audit to {filepath}...")
        with pd.ExcelWriter(filepath) as writer:
            # Descriptive Stats by Group
            for val in [self.comparable, self.non_comparable]:
                name = "Comp" if val == self.comparable else "NonComp"
                self.data[self.data[self.comp_col] == val][self.channels + [self.sales_col]].describe().to_excel(writer, sheet_name=f'{name}_Stats')
            
            # Correlation Comparison Matrix
            c_corr = self.data[self.data[self.comp_col]==1][self.channels + [self.sales_col]].corr()[[self.sales_col]]
            nc_corr = self.data[self.data[self.comp_col]==0][self.channels + [self.sales_col]].corr()[[self.sales_col]]
            comparison = c_corr.join(nc_corr, lsuffix='_Comp', rsuffix='_NonComp')
            comparison.to_excel(writer, sheet_name='Correlation_Pivot')

    # --- 6. HTML STAKEHOLDER EXPORT ---
    def export_to_html(self, filename="MMM_Validation_Report.html"):
        # filepath = os.path.join(self.output_s3, filename)
        filepath = "s3://cde-pci-train/citizen_data/transient/advanced_analytics/lokesh/MMM_US/Data_pipeline/mmm_framework/data_prep/dry_run/op/MMM_Validation_Report.html"
        print(f"Compiling HTML Stakeholder Report...")
        html_template = f"""
        <html>
        <head>
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 40px; background-color: #f9f9f9; }}
                .container {{ max-width: 1100px; margin: auto; background: white; padding: 30px; border-radius: 15px; box-shadow: 0 5px 15px rgba(0,0,0,0.05); }}
                h1 {{ color: #2c3e50; border-bottom: 4px solid #3498db; padding-bottom: 10px; }}
                h2 {{ color: #2980b9; margin-top: 30px; border-left: 5px solid #3498db; padding-left: 15px; }}
                .metric-card {{ display: inline-block; width: 30%; background: #ebf5fb; padding: 15px; margin: 10px; border-radius: 8px; text-align: center; }}
                img {{ width: 100%; border-radius: 10px; margin: 20px 0; border: 1px solid #eee; }}
                p {{ font-size: 1.1em; color: #555; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Multi-Dimensional MMM Validation</h1>
                
                <div class="card">
                    <h2>1. Revenue & Dimension Performance</h2>
                    <p>Comparison of weekly transient revenue between established (Comp) and new/shifting (Non-Comp) units, overlaid with holiday shocks.</p>
                    <img src="data:image/png;base64,{self.plots_b64['revenue_trend']}">
                </div>

                <div class="card">
                    <h2>2. Segmented Media Efficiency (Correlation)</h2>
                    <p>Analysis of how media channels correlate with sales differently across segments. Large gaps between Comp and Non-Comp suggest a need for hierarchical modeling.</p>
                    <img src="data:image/png;base64,{self.plots_b64['segmented_corr']}">
                </div>

                <div class="card">
                    <h2>3. Spend Distribution Detail</h2>
                    <p>Visualizing outliers and spend consistency. Channels with more "tail" (outliers) typically provide stronger training signals for the MMM.</p>
                    <img src="data:image/png;base64,{self.plots_b64['spend_dist']}">
                </div>
            </div>
        </body>
        </html>
        """

        # Write to a temp local file first
        local_path = '/opt/ml/processing/output/MMM_Validation_Report.html'
        with open(local_path, "w") as f:
            f.write(html_template)
        # Upload to S3
        s3 = boto3.client('s3')
        bucket = 'cde-pci-train'
        key = 'citizen_data/transient/advanced_analytics/lokesh/MMM_US/Data_pipeline/mmm_framework/data_prep/dry_run/op/MMM_Validation_Report.html'
        s3.upload_file(local_path, bucket, key)

        # with open(filepath, "w") as f:
        #     f.write(html_template)
        print(f"Report generated: {filepath}")

    # ----- main runner -----
    def run(self) -> StepResult:
        """
        Execute the data prep:
          - read from SQL via SQLReader (or injected reader)
          - apply translations & mapping
          - explode/pivot exposure metrics
          - write final parquet to output_s3
        """

        if self.sql_path is None and not self._reader:
            raise ValueError("sql_path must be provided in config or a reader must be injected for testing.")

        # 1. read
        try:
            self.logger.info("Running SQL reader with sql_path=%s", self.sql_path)
            df = self._run_sql_reader(sql_path=self.sql_path, s3_unload_path=self.s3_unload_path, sql_creds=self.sql_creds)
            if not isinstance(df, pd.DataFrame):
                raise TypeError("SQL reader returned non-DataFrame type: %s" % type(df))
            self.logger.info("SQL read finished, rows=%d cols=%d", df.shape[0], df.shape[1])
        except Exception as exc:
            self.logger.exception("Failed to read SQL data: %s", exc)
            raise
        
        # final_df = self.data.copy()
        final_df = df.copy()

        col_mapping = {
            "week_start": "Week_Start",
            "hldy_christmas_ind": "hldy_Christmas_ind",
            "tot_avail_rooms": "rooms_available",
            "tsa_volume": "TSA_Volume",
            "youtube_hotel_search": "Youtube_Hotel_Search",
            "hlt_bnsa_ratio": "HLT_BNSA_Ratio",
            "hlt_exp": "HLT_EXP",
            "branded_paid_search": "Branded_Paid_Search",
            "generic_paid_search": "Generic_Paid_Search",
            "total_affiliate": "Total_Affiliate",
            "traditional_meta": "Traditional_Meta",
            "sponsored_meta": "Sponsored_Meta",
            "lf_social": "LF_Social",
            "lf_display": "LF_Display",
            "lf_olv": "LF_OLV",
            "enterprise_linear_tv": "Enterprise_Linear_TV",
            "branded_linear_tv": "Branded_Linear_TV",
            "uf_social": "UF_Social",
            "fep": "FEP",
            "uf_olv": "UF_OLV",
            "uf_display": "UF_Display",
            "total_audio": "Total_Audio",
            "digital_partnerships": "Digital_Partnerships",
            "taba": "TABA",
            "ooh": "OOH",
            "other": "Other",
            "pmax": "PMax",
            "tot_room_revenue": "transient_revenue",
            "property_type": "Property_Type",
            "tot_adr": "total_adr",
            "google_hotel_search": "Google_Hotel_Search",
            "ota_spend": "OTA_Spend",
            "lf_card_linked_offers": "LF_Card_Linked_Offers"
        }

        final_df = final_df.rename(columns=col_mapping)
        # print(final_df.columns)

        final_df[self.date_col] = pd.to_datetime(final_df[self.date_col])
        print("minimum week start : ", final_df[self.date_col].min())

        # final_df[self.date_col] = pd.to_datetime(final_df[self.date_col]) - pd.Timedelta(days=1)
        final_df = final_df[final_df[self.date_col].dt.year>=2022]

        # final_df = final_df.merge(self.ota_data, on= self.date_col, how = 'left')
        # final_df = final_df.merge(self.search_data[['Week_Start', 'Google hotels: (United States)']], on = self.date_col, how = 'left')
        # final_df = final_df.rename(columns = {'Google hotels: (United States)':'Google_Hotel_Search'})

        final_df['OTA_Spend'] = final_df['OTA_Spend'].astype(float)
        final_df['HLT_BNSA_Ratio'] = final_df['HLT_BNSA_Ratio'].fillna(0.4961238212810332)
        final_df['HLT_EXP'] = final_df['HLT_EXP'].fillna(0.38341477136097796)

        final_df['Property_Type'] = final_df['Property_Type'].map({1: 'Comparable', 0: 'Non_Comparable'})

        print("null values count :")
        print(final_df[self.controls].isnull().sum())

        # final_df[self.controls] = final_df[self.controls].fillna(0)

        self.data = final_df.copy()
        print(self.data.columns)
        
        
        # final_df = final_df.fillna(0)

        # 4. write to S3 (or local)
        if self.output_s3 is None:
            # default local output for quick runs
            self.output_s3 = self._get_config("output_local_path", "/opt/ml/processing/output/train_v1.parquet")
            self.logger.warning("No output_s3 configured - writing to local path %s", self.output_s3)
        

        try:
            if self.perform_eda:
                print(self.run_health_audit())
                self.plot_revenue_segments()
                self.plot_segmented_correlations()
                self.plot_spend_boxen()
                self.export_to_excel()
                self.export_to_html()
        except Exception as exc:
            self.logger.exception("Failed writing output: %s", exc)
            raise
                

        try:

            self._write_parquet_to_s3(final_df, self.output_s3)
            self.logger.info("Wrote output to %s", self.output_s3)
        except Exception as exc:
            self.logger.exception("Failed writing output: %s", exc)
            raise

        artifacts = {"train_s3": self.output_s3}
        self.logger.info("DataPrepStep completed successfully")
        return StepResult(success=True, artifacts=artifacts)
