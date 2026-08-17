import os,json

def deterministic_explanation(ticker,metrics,prediction=None):
    risk=prediction.get("risk_class") if prediction else "N/A"; vol=metrics["annualized_volatility"]*100; dd=metrics["max_drawdown"]*100; var=metrics["historical_var_95"]*100
    s=f"{ticker} is classified as {risk} risk by the trained model. " if prediction else f"{ticker} was analyzed using historical risk metrics. "
    s+=f"Annualized historical volatility is approximately {vol:.2f}%, maximum drawdown is {dd:.2f}%, and historical one-day 95% VaR is {var:.2f}%. "
    if metrics.get("beta") is not None: s+=f"Estimated beta versus the benchmark is {metrics['beta']:.2f}. "
    return s+"These are historical/model-based estimates and are not guaranteed future outcomes or financial advice."

def ai_explanation(ticker,metrics,prediction=None):
    key=os.getenv("OPENAI_API_KEY"); model=os.getenv("OPENAI_MODEL"); base=os.getenv("OPENAI_BASE_URL") or None
    if not key or not model: return deterministic_explanation(ticker,metrics,prediction)
    try:
        from openai import OpenAI
        client=OpenAI(api_key=key,base_url=base); payload={"ticker":ticker,"metrics":metrics,"prediction":prediction}
        prompt="Explain this educational market-risk analysis in 3-5 concise sentences. Use ONLY the supplied JSON facts. Do not invent prices, news or investment recommendations. State that it is not financial advice.\n"+json.dumps(payload,default=str)
        return client.chat.completions.create(model=model,messages=[{"role":"user","content":prompt}],temperature=.1).choices[0].message.content.strip()
    except Exception: return deterministic_explanation(ticker,metrics,prediction)
