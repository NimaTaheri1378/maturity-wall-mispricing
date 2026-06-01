select date, dgs2, dgs5, dgs10, dgs30, t10y2y, t10y3m,
               bamlh0a0hym2, bamlc0a0cmey, dff, effr, sofr, tedrate
        from frb.rates_daily
        where date >= '2005-01-01' and date <= '2025-12-31'
