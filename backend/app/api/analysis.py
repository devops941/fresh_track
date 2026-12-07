import os
import pandas as pd
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from app.core.config import settings
from app.schemas.analysis import (
    DatasetSummaryResponse,
    FruitAnalysisResponse,
    EnvironmentalAnalysisResponse,
    FruitQualityItem,
    EnvironmentalMetric,
    ScatterPoint,
    ScatterDataResponse
)
from app.services.eda import (
    load_data,
    get_overall_summary,
    get_fruit_wise_summary,
    get_environmental_summary,
    get_correlation_matrix
)

router = APIRouter(prefix="/analysis", tags=["Exploratory Data Analysis"])

@router.get(
    "/summary",
    response_model=DatasetSummaryResponse,
    summary="Overall Dataset Summary",
    description="Returns aggregate observation counts, commodity distribution, and overall Good/Bad quality percentages from the cleaned dataset."
)
def get_dataset_summary() -> DatasetSummaryResponse:
    try:
        df = load_data(settings.PROCESSED_DATA_PATH)
        summary = get_overall_summary(df)
        
        good_count = summary["quality_counts"].get("Good", 0)
        bad_count = summary["quality_counts"].get("Bad", 0)
        
        return DatasetSummaryResponse(
            total_records=summary["total_records"],
            fruit_counts=summary["fruit_counts"],
            good_quality_count=good_count,
            bad_quality_count=bad_count,
            good_quality_percentage=summary["good_percentage"],
            bad_quality_percentage=summary["bad_percentage"],
            good_ratio=summary["good_percentage"],
            bad_ratio=summary["bad_percentage"],
            good_count=good_count,
            bad_count=bad_count
        )
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Cleaned dataset file is not available on server.")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to compute dataset summary.")

@router.get(
    "/fruits",
    response_model=FruitAnalysisResponse,
    summary="Fruit-Wise Quality Distribution",
    description="Returns cross-tabulated quality counts and Good/Bad percentages for Tomato, Banana, and Orange."
)
def get_fruits_analysis() -> FruitAnalysisResponse:
    try:
        df = load_data(settings.PROCESSED_DATA_PATH)
        fruit_data = get_fruit_wise_summary(df)
        
        fruit_items = {
            fruit: FruitQualityItem(
                total=data["total"],
                good_count=data["good_count"],
                bad_count=data["bad_count"],
                good_percentage=data["good_percentage"],
                bad_percentage=data["bad_percentage"]
            )
            for fruit, data in fruit_data.items()
        }
        
        # Dynamic summary across whatever commodities exist in the dataset
        if fruit_items:
            best = max(fruit_items.items(), key=lambda kv: kv[1].good_percentage)
            worst = min(fruit_items.items(), key=lambda kv: kv[1].good_percentage)
            summary_text = (
                f"Analyzed {len(fruit_items)} commodities. "
                f"{best[0]} has the highest fresh proportion ({best[1].good_percentage}% Good), "
                f"while {worst[0]} has the lowest ({worst[1].good_percentage}% Good)."
            )
        else:
            summary_text = "No commodity data available."
        
        return FruitAnalysisResponse(
            fruits=fruit_items,
            breakdown={fruit: {"good_ratio": item.good_percentage, "bad_ratio": item.bad_percentage, "total": item.total, "good_count": item.good_count, "bad_count": item.bad_count} for fruit, item in fruit_items.items()},
            summary=summary_text
        )
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Cleaned dataset file is not available on server.")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to compute fruit-wise analysis.")

@router.get(
    "/environment",
    response_model=EnvironmentalAnalysisResponse,
    summary="Environmental Telemetry Statistics",
    description="Returns mean, median, min, max, and std for temperature, humidity, light, and CO2, grouped by quality and fruit commodity."
)
def get_environmental_analysis() -> EnvironmentalAnalysisResponse:
    try:
        df = load_data(settings.PROCESSED_DATA_PATH)
        env_data = get_environmental_summary(df)
        
        # Build structured overall by quality
        overall_structured = {}
        for q, metrics in env_data["overall_by_quality"].items():
            overall_structured[q] = {
                param: EnvironmentalMetric(
                    mean=vals["mean"],
                    median=vals["median"],
                    std=vals["std"],
                    min=vals["min"],
                    max=vals["max"]
                )
                for param, vals in metrics.items()
            }
            
        insights = [
            "Continuous saturated humidity (mean 94.96% RH, std 0.64%) strongly correlates with the Bad quality condition.",
            "Light exposure above 25 Lux is exclusively associated with Bad quality, particularly in tomatoes.",
            "Good produce exhibits slightly lower median storage temperatures (23°C vs 24°C in Bad).",
            "CO2 levels show healthy respiration signatures (340 ppm) in fresh tomatoes and bananas."
        ]
        
        return EnvironmentalAnalysisResponse(
            overall_by_quality=overall_structured,
            grouped_by_fruit_and_quality=env_data["grouped_by_fruit_and_quality"],
            insights=insights
        )
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Cleaned dataset file is not available on server.")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to compute environmental analysis.")

@router.get(
    "/scatter-data",
    response_model=ScatterDataResponse,
    summary="Interactive Scatter Plot & Descriptive Statistics Data",
    description="Returns sample observations and Pandas-calculated descriptive statistics and correlations for interactive scatter plotting and regression analysis."
)
def get_scatter_data(fruit: str = "All", limit: int = 600) -> ScatterDataResponse:
    try:
        df = load_data(settings.PROCESSED_DATA_PATH)
        available_fruits = df["fruit"].unique().tolist()
        if fruit != "All" and fruit in available_fruits:
            filtered_df = df[df["fruit"] == fruit]
        else:
            filtered_df = df
        
        sample_size = min(limit, len(filtered_df))
        sample_df = filtered_df.sample(n=sample_size, random_state=42)
        
        points = [
            ScatterPoint(
                fruit=row["fruit"],
                temperature_c=float(row["temperature_c"]),
                humidity_percent=float(row["humidity_percent"]),
                light_lux=round(float(row["light_lux"]), 2),
                co2_ppm=float(row["co2_ppm"]),
                quality=row["quality"]
            )
            for _, row in sample_df.iterrows()
        ]
        
        num_cols = ["temperature_c", "humidity_percent", "light_lux", "co2_ppm"]
        desc = filtered_df[num_cols].describe().to_dict()
        desc_clean = {
            col: {
                "mean": round(desc[col]["mean"], 2),
                "std": round(desc[col]["std"], 2),
                "min": round(desc[col]["min"], 2),
                "25%": round(desc[col]["25%"], 2),
                "50%": round(desc[col]["50%"], 2),
                "75%": round(desc[col]["75%"], 2),
                "max": round(desc[col]["max"], 2)
            }
            for col in num_cols
        }
        
        corr = filtered_df[num_cols].corr().to_dict()
        corr_clean = {
            col1: {col2: round(corr[col1][col2], 3) for col2 in num_cols}
            for col1 in num_cols
        }
        
        return ScatterDataResponse(
            total_samples=len(points),
            points=points,
            descriptive_statistics=desc_clean,
            correlations=corr_clean
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to fetch scatter data.")


@router.get(
    "/dataset/download",
    summary="Download Cleaned Dataset (CSV)",
    description="Streams the preprocessed, cleaned multi-commodity dataset as a downloadable CSV file."
)
def download_cleaned_dataset() -> FileResponse:
    csv_path = settings.PROCESSED_DATA_PATH
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=503, detail="Cleaned dataset file is not available on server.")
    return FileResponse(
        path=str(csv_path),
        media_type="text/csv",
        filename="freshtrack_cleaned_dataset.csv"
    )


@router.get(
    "/typical-readings",
    summary="Typical Environmental Readings for a Commodity",
    description=(
        "Returns the representative (mean) temperature, humidity, light, and CO2 readings "
        "for a given fruit/vegetable and quality state, computed from the cleaned dataset. "
        "Used to display indicative storage conditions for photo-based analyses."
    )
)
def get_typical_readings(fruit: str, quality: str = "Good") -> dict:
    try:
        df = load_data(settings.PROCESSED_DATA_PATH)

        fruit_norm = (fruit or "").strip().capitalize()
        quality_norm = (quality or "Good").strip().capitalize()

        subset = df[df["fruit"] == fruit_norm]
        # Prefer rows matching the requested quality; fall back to all rows for the fruit
        q_subset = subset[subset["quality"] == quality_norm]
        if len(q_subset) > 0:
            subset = q_subset

        if len(subset) == 0:
            return {
                "success": False,
                "fruit": fruit_norm,
                "quality": quality_norm,
                "message": f"No dataset records found for '{fruit_norm}'.",
                "readings": None,
            }

        readings = {
            "temperature_c": round(float(subset["temperature_c"].mean()), 1),
            "humidity_percent": round(float(subset["humidity_percent"].mean()), 1),
            "light_lux": round(float(subset["light_lux"].mean()), 1),
            "co2_ppm": int(round(float(subset["co2_ppm"].mean()))),
        }
        return {
            "success": True,
            "fruit": fruit_norm,
            "quality": quality_norm,
            "sample_size": int(len(subset)),
            "readings": readings,
        }
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Cleaned dataset file is not available on server.")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to compute typical readings.")


@router.get(
    "/quality-trends",
    summary="Sensor Value vs Quality Rate (Binned)",
    description=(
        "For each of the 4 environmental sensors, splits the value range into 8 equal-width bins "
        "and computes Good/Bad percentages per bin. Used to render real sensor-vs-quality line charts."
    )
)
def get_quality_trends() -> dict:
    try:
        df = load_data(settings.PROCESSED_DATA_PATH)

        sensor_meta = {
            "temperature_c":    {"label": "Temperature", "unit": "°C"},
            "humidity_percent":  {"label": "Humidity",    "unit": "%"},
            "light_lux":         {"label": "Light",       "unit": "Lux"},
            "co2_ppm":           {"label": "CO₂",         "unit": "ppm"},
        }

        sensors_out = {}
        for sensor, meta in sensor_meta.items():
            col = df[sensor]
            bins_cut = pd.cut(col, bins=8)
            df["_bin"] = bins_cut
            grouped = df.groupby("_bin", observed=True)

            bins_list = []
            for interval, group in grouped:
                if len(group) == 0:
                    continue
                total = len(group)
                good_count = int((group["quality"] == "Good").sum())
                good_pct = round(good_count / total * 100, 1)
                bad_pct = round(100.0 - good_pct, 1)
                mid = round((interval.left + interval.right) / 2, 1)
                label = f"{round(interval.left, 1)}–{round(interval.right, 1)}"
                bins_list.append({
                    "label": label,
                    "mid": mid,
                    "count": total,
                    "good_percentage": good_pct,
                    "bad_percentage": bad_pct,
                })

            df.drop(columns=["_bin"], inplace=True)
            sensors_out[sensor] = {
                "label": meta["label"],
                "unit": meta["unit"],
                "bins": bins_list,
            }

        return {"success": True, "sensors": sensors_out}

    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Cleaned dataset file is not available on server.")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to compute quality trends.")


@router.get(
    "/correlation",
    summary="Pearson Correlation Matrix & Sensor Predictive Weights",
    description=(
        "Returns the full 5×5 Pearson correlation matrix (4 sensors + quality_binary) "
        "and normalized per-sensor predictive weights (absolute correlation with quality, "
        "summing to 100) for heatmap and driver/donut charts."
    )
)
def get_correlation() -> dict:
    try:
        df = load_data(settings.PROCESSED_DATA_PATH)
        corr = get_correlation_matrix(df)

        keys = corr["columns"]
        label_map = {
            "temperature_c":   "Temperature (°C)",
            "humidity_percent": "Humidity (%)",
            "light_lux":        "Light (Lux)",
            "co2_ppm":          "CO₂ (ppm)",
            "quality_binary":   "Quality (Good=1)",
        }
        labels = [label_map[k] for k in keys]

        matrix = [
            [corr["matrix"][row_key][col_key] for col_key in keys]
            for row_key in keys
        ]

        sensor_keys = ["temperature_c", "humidity_percent", "light_lux", "co2_ppm"]
        short_labels = {
            "temperature_c":   "Temperature",
            "humidity_percent": "Humidity",
            "light_lux":        "Light",
            "co2_ppm":          "CO₂",
        }
        raw_weights = {s: abs(corr["matrix"][s]["quality_binary"]) for s in sensor_keys}
        total_weight = sum(raw_weights.values())
        sensor_weights = sorted(
            [
                {
                    "key": s,
                    "label": short_labels[s],
                    "weight": round(raw_weights[s] / total_weight * 100, 1) if total_weight > 0 else 0.0,
                }
                for s in sensor_keys
            ],
            key=lambda x: x["weight"],
            reverse=True,
        )

        return {
            "success": True,
            "keys": keys,
            "labels": labels,
            "matrix": matrix,
            "sensor_weights": sensor_weights,
        }

    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Cleaned dataset file is not available on server.")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to compute correlation matrix.")

