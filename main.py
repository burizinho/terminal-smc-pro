import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from smartmoneyconcepts import smc
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Terminal SMC Pro", layout="wide", page_icon="🚀")
st.title("🚀 Terminal Quantitativo SMC")
st.markdown("Plataforma Institucional: Análise Algorítmica, Gráficos de Fluxo de Ordem e Backtesting.")

# --- BARRA LATERAL ---
st.sidebar.header("⚙️ Configurações Principais")
ativo_ticker = st.sidebar.text_input("Símbolo do Ativo (Ticker)", value="BTC-USD", help="Use tickers do Yahoo Finance. Ex: AAPL, EURUSD=X, ETH-USD, GC=F (Ouro), ZS=F (Soja).")
intervalo_opcao = st.sidebar.selectbox("Timeframe", ['1h', '1d', '1wk'], index=1)
periodos_frente = st.sidebar.slider("Prever quantos períodos à frente?", 1, 30, 5)

st.sidebar.markdown("---")
st.sidebar.header("🏦 Gestão de Banca (Position Sizing)")
capital_banca = st.sidebar.number_input("Capital da sua Conta (US$)", min_value=100.0, value=10000.0, step=100.0)
risco_por_trade = st.sidebar.slider("Risco por Operação (%)", 0.1, 5.0, 1.0, step=0.1)

st.sidebar.markdown("---")
st.sidebar.header("⚖️ Filtros e Risco/Retorno")
limiar_confianca = st.sidebar.slider("Confiança Mínima da IA (%)", 50, 90, 55)
multiplicador_atr = st.sidebar.number_input("Stop Loss (Multiplicador ATR)", min_value=0.5, max_value=5.0, value=1.5, step=0.1)
risco_retorno = st.sidebar.number_input("Take Profit (Rácio Risco/Retorno)", min_value=1.0, max_value=10.0, value=2.0, step=0.1)

st.sidebar.markdown("---")
st.sidebar.header("🧠 Afinação do Algoritmo")
n_arvores = st.sidebar.slider("Árvores de Decisão (Auto-ML)", min_value=50, max_value=500, value=150, step=50)

# --- FUNÇÕES CORE ---
@st.cache_data(ttl=3600)
def carregar_dados(ticker, intervalo):
    # Correção: Margem maior (5y e 10y) para garantir histórico no diário/semanal
    periodo_map = {'1h': '1mo', '1d': '5y', '1wk': '10y'}
    df = yf.download(ticker, period=periodo_map[intervalo], interval=intervalo, progress=False)
    
    if df.empty: return None
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.droplevel(1)
    df.dropna(inplace=True)
    if df.index.tz is not None: df.index = df.index.tz_localize(None)
    return df

@st.cache_data
def processar_indicadores(df):
    try:
        swing_hl = smc.swing_highs_lows(df)
        df['Tem_FVG'] = np.where(smc.fvg(df)['FVG'] != 0, 1, 0)
        
        bos_choch = smc.bos_choch(df, swing_hl)
        df['BOS'] = bos_choch['BOS']
        df['ChoCh'] = bos_choch['CHOCH']
        df['Order_Block'] = smc.ob(df, swing_hl)['OB']
        
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['Tendencia_Alta'] = np.where(df['Close'] > df['SMA_50'], 1, 0)
        
        df['Recent_High'] = df['High'].rolling(window=30).max()
        df['Recent_Low'] = df['Low'].rolling(window=30).min()
        df['Equilibrium'] = (df['Recent_High'] + df['Recent_Low']) / 2
        
        df['BSL_Sweep'] = np.where((df['High'] > df['Recent_High'].shift(1)) & (df['Close'] < df['Recent_High'].shift(1)), 1, 0)
        df['SSL_Sweep'] = np.where((df['Low'] < df['Recent_Low'].shift(1)) & (df['Close'] > df['Recent_Low'].shift(1)), 1, 0)
        
        # Detector de Squeeze (Compressão de Volatilidade)
        df['BB_Upper'] = df['SMA_50'] + 2 * df['Close'].rolling(50).std()
        df['BB_Lower'] = df['SMA_50'] - 2 * df['Close'].rolling(50).std()
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['SMA_50']
        df['Squeeze'] = np.where(df['BB_Width'] < df['BB_Width'].rolling(100).quantile(0.1), 1, 0)
        
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR'] = true_range.rolling(14).mean()
        
        df.fillna(0, inplace=True)
        return df
    except Exception as e:
        st.error(f"Erro ao processar indicadores: {e}")
        return None

def treinar_ia(df, periodos, n_estimadores):
    df['Futuro'] = df['Close'].shift(-periodos)
    df_mod = df.iloc[:-periodos].copy()
    df_mod['Alvo'] = np.where(df_mod['Futuro'] > df_mod['Close'], 1, 0)
    
    features = ['Tem_FVG', 'BOS', 'ChoCh', 'Order_Block', 'RSI', 'Tendencia_Alta', 'BSL_Sweep', 'SSL_Sweep', 'Squeeze']
    X = df_mod[features]
    y = df_mod['Alvo']
    
    if len(X) < 50: 
        return None, features, 0.0, None, None, None, 0.0, 0.0, None
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    modelo = RandomForestClassifier(n_estimators=n_estimadores, max_depth=6, random_state=42)
    modelo.fit(X_train, y_train)
    
    previsoes = modelo.predict(X_test)
    acc = accuracy_score(y_test, previsoes)
    
    df_test = df_mod.loc[X_test.index].copy()
    df_test['Previsao'] = previsoes
    df_test['Retorno_Periodo'] = (df_test['Futuro'] - df_test['Close']) / df_test['Close']
    df_test['Estrategia_Retorno'] = np.where(df_test['Previsao'] == 1, df_test['Retorno_Periodo'], -df_test['Retorno_Periodo'])
    df_test['Capital_Acumulado'] = (1 + df_test['Estrategia_Retorno']).cumprod() * 1000 
    
    df_test['Pico_Capital'] = df_test['Capital_Acumulado'].cummax()
    df_test['Drawdown'] = (df_test['Capital_Acumulado'] - df_test['Pico_Capital']) / df_test['Pico_Capital']
    max_drawdown = df_test['Drawdown'].min() * 100
    
    retorno_medio = df_test['Estrategia_Retorno'].mean()
    desvio_padrao = df_test['Estrategia_Retorno'].std()
    sharpe_ratio = (retorno_medio / desvio_padrao) * np.sqrt(252 if intervalo_opcao == '1d' else (365 if intervalo_opcao == '1h' else 52)) if desvio_padrao != 0 else 0
    
    return modelo, features, acc, df_test['Capital_Acumulado'], X_test.index, y_test, max_drawdown, sharpe_ratio, df_test

@st.cache_data(show_spinner="A procurar o horizonte ótimo...")
def encontrar_melhor_horizonte(df, features, n_arvores, max_periodos=30):
    melhor_confianca = 0
    melhor_periodo = 1
    melhor_sinal = "NEUTRO"
    
    # Proteção: Se o dataframe for muito curto, aborta a procura
    if len(df) < 50:
        return melhor_periodo, melhor_confianca, melhor_sinal
        
    X_atual = df.iloc[-1:][features]
    
    for p in range(1, max_periodos + 1):
        df_mod = df.copy()
        df_mod['Futuro'] = df_mod['Close'].shift(-p)
        df_mod['Alvo'] = np.where(df_mod['Futuro'] > df_mod['Close'], 1, 0)
        df_train = df_mod.iloc[:-p].copy()
        X = df_train[features]
        y = df_train['Alvo']
        
        if len(X) < 50: continue
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, shuffle=False)
        modelo = RandomForestClassifier(n_estimators=min(n_arvores, 100), max_depth=5, random_state=42)
        modelo.fit(X_train, y_train)
        
        prob = max(modelo.predict_proba(X_atual)[0]) * 100
        if prob > melhor_confianca:
            melhor_confianca = prob
            melhor_periodo = p
            melhor_sinal = "ALTA 📈" if modelo.predict(X_atual)[0] == 1 else "QUEDA 📉"
            
    return melhor_periodo, melhor_confianca, melhor_sinal

# --- EXECUÇÃO PRINCIPAL ---
df_bruto = carregar_dados(ativo_ticker, intervalo_opcao)

if df_bruto is not None:
    df_final = processar_indicadores(df_bruto.copy())
    
    if df_final is not None:
        modelo, features, acc, capital_curve, test_dates, y_test, max_dd, sharpe, df_test_log = treinar_ia(df_final, periodos_frente, n_arvores)
        ultimo = df_final.iloc[-1:]
        X_atual = ultimo[features]
        preco = float(ultimo['Close'].iloc[0])
        atr_atual = float(ultimo['ATR'].iloc[0])
        preco_eq = float(ultimo['Equilibrium'].iloc[0])
        
        # Variáveis globais para os desenhos do gráfico e painel
        sinal = "NEUTRO ⏳ (Aguardar)"
        cor = "off"
        stop_loss, take_profit, parcial_alvo = 0, 0, 0
        prev, conf = -1, 0
        
        if modelo:
            prev = modelo.predict(X_atual)[0]
            conf = max(modelo.predict_proba(X_atual)[0]) * 100
            
            if conf >= limiar_confianca:
                sinal, cor = ("ALTA 📈", "normal") if prev == 1 else ("QUEDA 📉", "inverse")
                
                distancia_stop = atr_atual * multiplicador_atr 
                if prev == 1:
                    stop_loss = preco - distancia_stop
                    take_profit = preco + (distancia_stop * risco_retorno) 
                    parcial_alvo = preco + distancia_stop
                else:
                    stop_loss = preco + distancia_stop
                    take_profit = preco - (distancia_stop * risco_retorno)
                    parcial_alvo = preco - distancia_stop
            else:
                sinal, cor = ("NEUTRO ⏳ (Aguardar)", "off")
        
        # --- ESTRUTURA DE ABAS (TABS) ---
        tab_setup, tab_grafico, tab_backtest = st.tabs([
            "🎯 Setup & Execução", 
            "📈 Gráfico Institucional", 
            "🧪 Backtesting & Performance"
        ])
        
        # ==========================================
        # ABA 1: SETUP & EXECUÇÃO
        # ==========================================
        with tab_setup:
            st.markdown(f"### Visão Geral do Mercado - **{ativo_ticker}**")
            c1, c2, c3 = st.columns(3)
            c1.metric(f"Preço {ativo_ticker} Atual", f"US$ {preco:,.2f}")
            c2.metric(f"Previsão ({periodos_frente} períodos)", sinal, delta_color=cor)
            c3.metric("Confiança da IA", f"{conf:.1f}%")
            
            if modelo is not None:
                melhor_p, melhor_c, melhor_s = encontrar_melhor_horizonte(df_final, features, n_arvores, 30)
                if melhor_p != periodos_frente and melhor_c > conf:
                    st.info(f"🏆 **Radar Quantitativo:** A IA testou os 30 horizontes e descobriu que a maior certeza atual é para **{melhor_p} períodos**, com **{melhor_c:.1f}%** de probabilidade de **{melhor_s}**. Ajuste o slider!")
                elif melhor_p == periodos_frente:
                    st.success(f"🏆 **Radar Quantitativo:** Excelente escolha! Os **{melhor_p} períodos** possuem a maior probabilidade de acerto encontrada ({melhor_c:.1f}%).")

            st.markdown("---")
            st.subheader("🎯 Dimensionamento de Posição e Execução")
            
            if sinal == "NEUTRO ⏳ (Aguardar)":
                st.warning("⚠️ **A recomendação atual é FICAR DE FORA.** A Inteligência Artificial não tem confiança suficiente para sugerir uma entrada segura neste momento.")
            else:
                valor_em_risco = capital_banca * (risco_por_trade / 100)
                tamanho_posicao = valor_em_risco / distancia_stop if distancia_stop > 0 else 0
                custo_total_operacao = tamanho_posicao * preco
                lucro_potencial = valor_em_risco * risco_retorno
                perc_stop = (distancia_stop / preco) * 100
                alavancagem = custo_total_operacao / capital_banca if capital_banca > 0 else 1
                
                st.markdown(f"**Gestão de Risco Exata:** Arriscando **{risco_por_trade}%** de uma conta de **US$ {capital_banca:,.2f}**, a perda máxima aceitável é de **US$ {valor_em_risco:,.2f}**.")
                
                c_size1, c_size2, c_size3 = st.columns(3)
                nome_moeda = ativo_ticker.split('-')[0] if '-' in ativo_ticker else ativo_ticker
                c_size1.metric(f"Tamanho (Unidades de {nome_moeda})", f"{tamanho_posicao:.4f}")
                c_size2.metric("Tamanho Financeiro", f"US$ {custo_total_operacao:,.2f}")
                
                if alavancagem > 1: c_size3.metric("Alavancagem Necessária", f"{alavancagem:.1f}x", "Cuidado: Requer Margem", delta_color="inverse")
                else: c_size3.metric("Alavancagem", "1x (Spot)", "Capital Suficiente", delta_color="normal")
                
                if prev == 1: st.success(f"📈 **AÇÃO (LONG):** Comprar a mercado ao preço de **US$ {preco:,.2f}**")
                else: st.error(f"📉 **AÇÃO (SHORT):** Vender a descoberto ao preço de **US$ {preco:,.2f}**")
                
                col_sl, col_tp, col_rr = st.columns(3)
                col_sl.error(f"🛑 **Stop Loss ({perc_stop:.2f}%):** US$ {stop_loss:,.2f}")
                col_tp.success(f"✅ **Take Profit:** US$ {take_profit:,.2f}")
                col_rr.info(f"⚖️ **Projeção:** Risco US$ {valor_em_risco:,.2f} ➔ Ganho US$ {lucro_potencial:,.2f}")
                st.info(f"🛡️ **Gestão Dinâmica:** Quando o preço atingir **US$ {parcial_alvo:,.2f}** (Rácio 1:1), feche metade da posição e mova o Stop Loss para **US$ {preco:,.2f}** (Breakeven).")

            st.markdown("---")
            st.subheader("🎯 Índice de Confluência (SMC Sniper Score)")
            
            score_smc = 0
            if prev == 1: 
                if ultimo['Tendencia_Alta'].iloc[0] == 1: score_smc += 20 
                if ultimo['RSI'].iloc[0] < 45: score_smc += 20            
                if preco < preco_eq: score_smc += 20                      
                if ultimo['Order_Block'].iloc[0] == 1: score_smc += 20    
                if ultimo['SSL_Sweep'].iloc[0] == 1: score_smc += 20      
            elif prev == 0: 
                if ultimo['Tendencia_Alta'].iloc[0] == 0: score_smc += 20 
                if ultimo['RSI'].iloc[0] > 55: score_smc += 20            
                if preco > preco_eq: score_smc += 20                      
                if ultimo['Order_Block'].iloc[0] == -1: score_smc += 20   
                if ultimo['BSL_Sweep'].iloc[0] == 1: score_smc += 20      

            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number", value = score_smc, title = {'text': "Confluência Mecânica (%)", 'font': {'size': 16}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"}, 'bar': {'color': "white"},
                    'steps': [{'range': [0, 59], 'color': "rgba(255, 0, 0, 0.6)"}, {'range': [60, 79], 'color': "rgba(255, 165, 0, 0.6)"}, {'range': [80, 100], 'color': "rgba(0, 255, 0, 0.6)"}],
                    'threshold': {'line': {'color': "cyan", 'width': 4}, 'thickness': 0.75, 'value': 80}}
            ))
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20), template="plotly_dark")
            
            col_g1, col_g2 = st.columns([0.4, 0.6])
            with col_g1: st.plotly_chart(fig_gauge, use_container_width=True)
            with col_g2:
                st.write("### Qualidade do *Setup*")
                if score_smc >= 80: st.success("🔥 **Setup A+ (Sniper):** Condições perfeitas! Elevada confluência institucional.")
                elif score_smc >= 60: st.warning("⚠️ **Setup B (Padrão):** Oportunidade válida, mas com divergências. Considere reduzir o risco.")
                else: st.error("🛑 **Setup C (Baixa Qualidade):** Demasiados fatores contraditórios. Evite operar ou use risco mínimo.")

            st.markdown("---")
            st.subheader("🤖 Como a IA chegou a esta conclusão?")
            motivos = []
            
            if ultimo['Squeeze'].iloc[0] == 1: motivos.append("🗜️ **Compressão Detetada (Squeeze):** O mercado está anormalmente esmagado. O *Smart Money* está a acumular em silêncio para um movimento explosivo iminente.")
            else: motivos.append("🌊 **Volatilidade:** O mercado flui com volatilidade normal, sem sinais de acumulação silenciosa.")
            
            if ultimo['Tendencia_Alta'].iloc[0] == 1: motivos.append("📈 **Tendência Macro:** Preço acima da média de 50 períodos (ALTA).")
            else: motivos.append("📉 **Tendência Macro:** Preço abaixo da média de 50 períodos (BAIXA).")
                
            rsi = ultimo['RSI'].iloc[0]
            if rsi < 40: motivos.append(f"🔋 **Exaustão (RSI = {rsi:.0f}):** Sobrevendido (barato), favorecendo repiques de alta.")
            elif rsi > 60: motivos.append(f"🔥 **Exaustão (RSI = {rsi:.0f}):** Sobrecomprado (esticado), favorecendo correções de baixa.")
            else: motivos.append(f"⚖️ **Exaustão (RSI = {rsi:.0f}):** Força relativa neutra.")
            
            if preco < preco_eq: motivos.append("🛒 **Zonas de Preço:** O ativo encontra-se na zona de **Discount (Barato)**.")
            else: motivos.append("💰 **Zonas de Preço:** O ativo encontra-se na zona de **Premium (Caro)**.")
                
            smc_events = False
            if ultimo['Order_Block'].iloc[0] == 1:
                motivos.append("🏦 **Pegada Institucional:** Bloco de Ordem de COMPRA recente.")
                smc_events = True
            elif ultimo['Order_Block'].iloc[0] == -1:
                motivos.append("🏦 **Pegada Institucional:** Bloco de Ordem de VENDA recente.")
                smc_events = True
                
            if ultimo['SSL_Sweep'].iloc[0] == 1 or ultimo['BSL_Sweep'].iloc[0] == 1:
                motivos.append("🚨 **Manipulação (Fakeout):** Bancos acabaram de capturar liquidez nos topos/fundos.")
                smc_events = True

            if not smc_events: motivos.append("🕵️ **Pegada Institucional:** Sem formações agressivas de Smart Money no candle atual.")

            with st.expander("Ver a Lógica Detalhada da IA", expanded=True):
                for motivo in motivos: st.markdown(f"- {motivo}")

        # ==========================================
        # ABA 2: GRÁFICO INSTITUCIONAL
        # ==========================================
        with tab_grafico:
            st.markdown(f"**{ativo_ticker}** | Preço: US$ {preco:,.2f} | Sinal Atual: {sinal if modelo else 'N/A'}")
            
            df_plot = df_final.tail(150) 
            
            min_price, max_price = df_plot['Low'].min(), df_plot['High'].max()
            bins = np.linspace(min_price, max_price, 50)
            df_plot_copy = df_plot.copy()
            df_plot_copy['Price_Bin'] = np.digitize(df_plot_copy['Close'], bins)
            volume_by_bin = df_plot_copy.groupby('Price_Bin')['Volume'].sum()
            
            poc_bin_index = volume_by_bin.idxmax()
            poc_price = bins[poc_bin_index - 1] if poc_bin_index > 0 else bins[0]
            
            total_vol = volume_by_bin.sum()
            sorted_bins = volume_by_bin.sort_values(ascending=False)
            cum_vol, va_bins = 0, []
            for b, v in sorted_bins.items():
                cum_vol += v
                va_bins.append(b)
                if cum_vol >= total_vol * 0.70: break
            
            vah_price = bins[max(va_bins)] if max(va_bins) < len(bins) else bins[-1]
            val_price = bins[min(va_bins) - 1] if min(va_bins) > 0 else bins[0]
            
            last_high, last_low = df_plot['Recent_High'].iloc[-1], df_plot['Recent_Low'].iloc[-1]
            diff_hl = last_high - last_low
            
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.8, 0.2])
            fig.add_trace(go.Candlestick(x=df_plot.index, open=df_plot['Open'], high=df_plot['High'], low=df_plot['Low'], close=df_plot['Close'], name=ativo_ticker), row=1, col=1)
            
            cores_volume = ['green' if close >= open else 'red' for close, open in zip(df_plot['Close'], df_plot['Open'])]
            fig.add_trace(go.Bar(x=df_plot.index, y=df_plot['Volume'], marker_color=cores_volume, name="Volume"), row=2, col=1)
            fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['SMA_50'], line=dict(color='orange', width=1), name="SMA 50"), row=1, col=1)
            
            # Projeção Visual de Risco/Retorno no Gráfico
            if sinal != "NEUTRO ⏳ (Aguardar)":
                if intervalo_opcao == '1h': td = pd.Timedelta(hours=periodos_frente)
                elif intervalo_opcao == '1d': td = pd.Timedelta(days=periodos_frente)
                else: td = pd.Timedelta(weeks=periodos_frente)
                
                data_atual = df_plot.index[-1]
                data_futura = data_atual + td
                
                if prev == 1: # Desenha CAIXAS DE COMPRA
                    fig.add_shape(type="rect", x0=data_atual, y0=preco, x1=data_futura, y1=take_profit, fillcolor="rgba(0, 255, 0, 0.2)", line=dict(color="rgba(0, 255, 0, 0.6)", width=1), layer="below", row=1, col=1)
                    fig.add_shape(type="rect", x0=data_atual, y0=stop_loss, x1=data_futura, y1=preco, fillcolor="rgba(255, 0, 0, 0.2)", line=dict(color="rgba(255, 0, 0, 0.6)", width=1), layer="below", row=1, col=1)
                    fig.add_hline(y=parcial_alvo, line_dash="dot", line_color="lime", annotation_text="Parcial / Risco Zero", row=1, col=1)
                else: # Desenha CAIXAS DE VENDA
                    fig.add_shape(type="rect", x0=data_atual, y0=take_profit, x1=data_futura, y1=preco, fillcolor="rgba(0, 255, 0, 0.2)", line=dict(color="rgba(0, 255, 0, 0.6)", width=1), layer="below", row=1, col=1)
                    fig.add_shape(type="rect", x0=data_atual, y0=preco, x1=data_futura, y1=stop_loss, fillcolor="rgba(255, 0, 0, 0.2)", line=dict(color="rgba(255, 0, 0, 0.6)", width=1), layer="below", row=1, col=1)
                    fig.add_hline(y=parcial_alvo, line_dash="dot", line_color="lime", annotation_text="Parcial / Risco Zero", row=1, col=1)

            choch_alta = df_plot[df_plot['ChoCh'] == 1]
            choch_baixa = df_plot[df_plot['ChoCh'] == -1]
            fig.add_trace(go.Scatter(x=choch_alta.index, y=choch_alta['Low'] * 0.98, mode='markers+text', marker=dict(symbol='triangle-up', size=12, color='lime'), text="ChoCh", textposition="bottom center"), row=1, col=1)
            fig.add_trace(go.Scatter(x=choch_baixa.index, y=choch_baixa['High'] * 1.02, mode='markers+text', marker=dict(symbol='triangle-down', size=12, color='red'), text="ChoCh", textposition="top center"), row=1, col=1)
            
            sweep_bsl = df_plot[df_plot['BSL_Sweep'] == 1]
            sweep_ssl = df_plot[df_plot['SSL_Sweep'] == 1]
            fig.add_trace(go.Scatter(x=sweep_bsl.index, y=sweep_bsl['High'] * 1.01, mode='markers+text', marker=dict(symbol='x', size=10, color='purple'), text="🚨 Sweep", textposition="top center"), row=1, col=1)
            fig.add_trace(go.Scatter(x=sweep_ssl.index, y=sweep_ssl['Low'] * 0.99, mode='markers+text', marker=dict(symbol='x', size=10, color='purple'), text="🚨 Sweep", textposition="bottom center"), row=1, col=1)

            for idx, row in df_plot[df_plot['Order_Block'] == 1].tail(3).iterrows(): fig.add_shape(type="rect", x0=idx, y0=row['Low'], x1=df_plot.index[-1], y1=row['High'], fillcolor="rgba(0, 255, 0, 0.15)", line=dict(color="rgba(0, 255, 0, 0.5)", width=1), layer="below", row=1, col=1)
            for idx, row in df_plot[df_plot['Order_Block'] == -1].tail(3).iterrows(): fig.add_shape(type="rect", x0=idx, y0=row['Low'], x1=df_plot.index[-1], y1=row['High'], fillcolor="rgba(255, 0, 0, 0.15)", line=dict(color="rgba(255, 0, 0, 0.5)", width=1), layer="below", row=1, col=1)

            fig.add_hline(y=last_high, line_dash="dash", line_color="rgba(255, 0, 0, 0.6)", row=1, col=1)
            fig.add_hline(y=last_low, line_dash="dash", line_color="rgba(0, 255, 0, 0.6)", row=1, col=1)
            fig.add_hrect(y0=val_price, y1=vah_price, fillcolor="rgba(255, 255, 0, 0.05)", line_width=0, layer="below", row=1, col=1)
            fig.add_hline(y=vah_price, line_dash="dot", line_color="rgba(255, 255, 0, 0.5)", row=1, col=1)
            fig.add_hline(y=val_price, line_dash="dot", line_color="rgba(255, 255, 0, 0.5)", row=1, col=1)
            fig.add_hline(y=poc_price, line_dash="solid", line_color="yellow", line_width=2, row=1, col=1)
            
            fvg_b, fvg_s = [], []
            for i in range(2, len(df_plot)):
                if df_plot['Low'].iloc[i] > df_plot['High'].iloc[i-2]: fvg_b.append({'x0': df_plot.index[i-1], 'x1': df_plot.index[-1], 'y0': df_plot['High'].iloc[i-2], 'y1': df_plot['Low'].iloc[i]})
                if df_plot['High'].iloc[i] < df_plot['Low'].iloc[i-2]: fvg_s.append({'x0': df_plot.index[i-1], 'x1': df_plot.index[-1], 'y0': df_plot['High'].iloc[i], 'y1': df_plot['Low'].iloc[i-2]})
            for gap in fvg_b[-2:] + fvg_s[-2:]: fig.add_shape(type="rect", x0=gap['x0'], y0=gap['y0'], x1=gap['x1'], y1=gap['y1'], fillcolor="rgba(0, 191, 255, 0.2)", line_width=0, layer="below", row=1, col=1)

            if ultimo['Tendencia_Alta'].iloc[0] == 1:
                fig.add_hline(y=last_high - (diff_hl * 0.618), line_dash="dot", line_color="cyan", annotation_text="OTE 61.8%", row=1, col=1)
                fig.add_hline(y=last_high - (diff_hl * 0.786), line_dash="dot", line_color="cyan", annotation_text="OTE 78.6%", row=1, col=1)
            else:
                fig.add_hline(y=last_low + (diff_hl * 0.618), line_dash="dot", line_color="magenta", annotation_text="OTE 61.8%", row=1, col=1)
                fig.add_hline(y=last_low + (diff_hl * 0.786), line_dash="dot", line_color="magenta", annotation_text="OTE 78.6%", row=1, col=1)

            fig.update_layout(xaxis_rangeslider_visible=False, template="plotly_dark", height=850, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        # ==========================================
        # ABA 3: BACKTESTING & PERFORMANCE
        # ==========================================
        with tab_backtest:
            st.markdown("### 🧪 Laboratório Quantitativo")
            st.write(f"Simulação do desempenho do algoritmo ({n_arvores} Árvores) nos dados recentes de validação.")
            
            if modelo is not None:
                c_acc, c_lucro, c_risk = st.columns(3)
                c_acc.metric("Acurácia Direcional (Win Rate)", f"{acc*100:.1f}%")
                
                lucro_final = capital_curve.iloc[-1] if capital_curve is not None else 1000
                retorno_pct = ((lucro_final - 1000) / 1000) * 100
                c_lucro.metric("Retorno Simulado", f"US$ {lucro_final:,.2f}", f"{retorno_pct:.2f}% (Base: US$ 1,000)")
                c_risk.metric("Risco / Desempenho", f"Sharpe: {sharpe:.2f}", f"Max DD: {max_dd:.1f}%", delta_color="inverse")
                
                st.subheader("📈 Curva de Capital (Equity Curve)")
                if capital_curve is not None:
                    fig_eq = go.Figure()
                    fig_eq.add_trace(go.Scatter(x=test_dates, y=capital_curve, mode='lines', name='Curva', line=dict(color='cyan', width=2)))
                    fig_eq.add_hline(y=1000, line_dash="dash", line_color="gray")
                    fig_eq.update_layout(template="plotly_dark", height=400, yaxis_title="Saldo (US$)")
                    st.plotly_chart(fig_eq, use_container_width=True)
                    
                st.markdown("---")
                col_tlog, col_btn = st.columns([0.8, 0.2])
                with col_tlog: st.subheader("📋 Registo de Simulação (Trade Log)")
                
                if df_test_log is not None:
                    df_log = df_test_log[['Close', 'Previsao', 'Retorno_Periodo', 'Capital_Acumulado']].copy()
                    df_log['Sinal'] = np.where(df_log['Previsao'] == 1, 'LONG 📈', 'SHORT 📉')
                    df_log['Lucro/Prejuízo'] = (df_log['Retorno_Periodo'] * 100).map("{:.2f}%".format)
                    df_log['Saldo'] = df_log['Capital_Acumulado'].map("US$ {:,.2f}".format)
                    df_log['Preço'] = df_log['Close'].map("US$ {:,.2f}".format)
                    df_log = df_log[['Preço', 'Sinal', 'Lucro/Prejuízo', 'Saldo']]
                    
                    with col_btn:
                        st.download_button(label="📥 CSV", data=df_log.to_csv().encode('utf-8'), file_name=f'tradelog_{ativo_ticker}.csv', mime='text/csv')
                    st.dataframe(df_log.tail(15).sort_index(ascending=False), use_container_width=True)
                
                st.markdown("---")
                st.subheader("🧠 Cérebro da IA (Feature Importance)")
                df_imp = pd.DataFrame({'Indicador': features, 'Importância': modelo.feature_importances_}).sort_values(by='Importância', ascending=True)
                fig_imp = go.Figure(go.Bar(x=df_imp['Importância'], y=df_imp['Indicador'], orientation='h', marker_color='royalblue'))
                fig_imp.update_layout(template="plotly_dark", height=350)
                st.plotly_chart(fig_imp, use_container_width=True)
            else:
                st.warning("⚠️ O ativo selecionado tem histórico insuficiente ou falta de liquidez no timeframe selecionado. A Inteligência Artificial requer pelo menos 50 velas para treinar e apresentar a simulação gráfica completa.")
