import os
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
import matplotlib.pyplot as plt

DIR_PATH = os.path.dirname(os.path.realpath(__file__)) + "/"
DATE_ST = "2003-01-01"
DATE_ED = "2019-11-01"
TICKERS = ["^TWII", "0050.TW", "2002.TW", "2317.TW", "2330.TW", "2882.TW"]

SECURITY_CODE = {
   "^TWII"   : "台灣加權指數TAIEX",
   "0050.TW" : "元大台灣50",
   "2002.TW" : "中鋼",
   "2317.TW" : "鴻海",
   "2330.TW" : "台積電",
   "2882.TW" : "國泰金"
}

def portfolio_return(w, avg):
    ''' Calculate portfolio return '''
    return np.sum(avg * w)

def portfolio_risk(w, cov):
    ''' Calculate portfolio risk (standard deviation) '''
    return np.sqrt(w @ cov @ w)

def calc_frontier(assets, annual_return, cov_matrix, num_samples=100):
    avg = annual_return[assets].values
    cov = cov_matrix.loc[assets, assets].values
    #print(cov)

    w_range = np.linspace(-1.0, 1.0, num_samples)

    port_returns = []
    port_risks = []

    for w in w_range:
        weights = np.array([w, 1.0 - w])
        r = portfolio_return(weights, avg)
        v = portfolio_risk(weights, cov)

        port_returns.append(r)
        port_risks.append(v)

    return np.array(port_risks), np.array(port_returns)

def plt_efficient_frontier(port_risks, port_returns, 
                           ax, color_='blue', linestyle_='-', 
                           label_='Efficient Frontier'):
   port_risks *= 100.0
   port_returns *= 100.0
   
   line, = ax.plot(
            port_risks,
            port_returns,
            color=color_,
            linestyle=linestyle_,
            linewidth=2.0,
            label=label_
    )
   return line

if __name__ == "__main__":
   result = {}
   for ticker in TICKERS:
      stock = yf.Ticker(ticker)
      df = stock.history(start=DATE_ST, end=DATE_ED, auto_adjust=False)

      # 月底還原收盤價
      monthly_price = df["Adj Close"].resample("M").last()
      ret = monthly_price.pct_change()

      result[ticker] = ret

   monthly_return = pd.DataFrame(result)

   monthly_return = monthly_return.loc["2003-02" : "2019-10"]

   print(monthly_return)

   output_path = DIR_PATH + "data/monthly_return.csv"
   monthly_return.to_csv(output_path, encoding="utf-8")

   # 取最近60個月資料
   last_60 = monthly_return.tail(60)

   # 計算年化報酬
   annual_return = last_60.mean() * 12.0
   #annual_return = (1.0 + last_60).prod()**(12.0 / len(last_60)) - 1.0 # 考慮複利

   # 計算標準差（波動度）
   annual_vol = last_60.std() * np.sqrt(12)

   # 相關係數矩陣
   corr_matrix = last_60.corr()

   vol_val = annual_vol.values
   cov_val= corr_matrix.values *  vol_val[:, None] *  vol_val[None, :]
   cov_matrix = pd.DataFrame(cov_val, index=corr_matrix.index, columns=corr_matrix.columns)
   del vol_val, cov_val

   print("近60個月年化報酬:")
   print(annual_return)

   print("近60個月標準差:")
   print(annual_vol)  

   print("相關係數矩陣:")
   print(corr_matrix)

   print("共變異數矩陣:")
   print(cov_matrix)

   assets1 = ["2002.TW", "2330.TW"]
   risk1, ret1 = calc_frontier(assets1, annual_return, cov_matrix)
   assets2 = ["2317.TW", "2330.TW"]
   risk2, ret2 = calc_frontier(assets2, annual_return, cov_matrix)   
   assets3 = ["2882.TW", "2330.TW"]
   risk3, ret3 = calc_frontier(assets3, annual_return, cov_matrix)

   fig, ax = plt.subplots(figsize=(10, 7))
   line1 = plt_efficient_frontier(risk1, ret1, ax, label_=assets1[0] + "+" + assets1[1])
   line2 = plt_efficient_frontier(risk2, ret2, ax, color_='orange', linestyle_='-.', label_=assets2[0] + "+" + assets2[1])
   line3 = plt_efficient_frontier(risk3, ret3, ax, color_='black', linestyle_='--', label_=assets3[0] + "+" + assets3[1])
   for asset_name in TICKERS:
      asset_risk = annual_vol[asset_name] * 100.0
      asset_return = annual_return[asset_name] * 100.0
      ax.scatter(asset_risk, asset_return, 
         color='magenta', s=20, zorder=5, marker='x', label=asset_name)
      ax.annotate(asset_name, 
         xy=(asset_risk, asset_return),
         xytext=(asset_risk, asset_return - 0.01 * 100.0),
         fontsize=7, fontweight='bold')

   ax.set_xlabel('Risk (Standard Deviation) [%]', fontsize=12)
   ax.set_ylabel('Expected Return [%]', fontsize=12)
   start_date = last_60.index.min()
   end_date = last_60.index.max()
   ax.set_title(
      f"Efficient Frontier ({start_date.strftime('%Y-%m-%d')} ~ {end_date.strftime('%Y-%m-%d')})",
      fontsize=14,
      fontweight='bold'
   )
   ax.grid(True, alpha=0.3, linestyle='--')
   ax.legend(handles=[line1, line2, line3], loc='lower right', fontsize=10)   

   plt.tight_layout()
   #plt.savefig(DIR_PATH + "efficient_frontier.png", dpi=300, bbox_inches='tight')
   plt.show()
 
