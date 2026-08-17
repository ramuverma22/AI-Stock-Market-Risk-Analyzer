from pathlib import Path
from fastapi import FastAPI,HTTPException
from dotenv import load_dotenv
from src.data import load_data
from src.risk import risk_metrics
from src.model import load_model,predict_latest
from src.explain import ai_explanation
load_dotenv(); app=FastAPI(title="AI Stock Market Risk Analyzer",version="1.0")
ROOT=Path(__file__).resolve().parents[1]; MODEL=ROOT/"models/risk_model.joblib"; CSV=ROOT/"data/sample_market_data.csv"
@app.get("/")
def root(): return {"name":"AI Stock Market Risk Analyzer","docs":"/docs"}
@app.get("/risk")
def risk(ticker:str="SAMPLE",period:str="2y"):
    try:
        source="Yahoo Finance" if ticker.upper()!="SAMPLE" else "CSV"; df=load_data(source,ticker,period,str(CSV)); benchmark=None
        if source=="Yahoo Finance":
            try: benchmark=load_data("Yahoo Finance","^GSPC",period,str(CSV))
            except Exception: pass
        metrics=risk_metrics(df,benchmark); pred=predict_latest(df,load_model(MODEL)) if MODEL.exists() else None
        return {"ticker":ticker.upper(),"rows":len(df),"metrics":metrics,"prediction":pred,"explanation":ai_explanation(ticker.upper(),metrics,pred)}
    except Exception as e: raise HTTPException(status_code=400,detail=str(e))
