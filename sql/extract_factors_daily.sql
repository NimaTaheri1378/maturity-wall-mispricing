select date, mktrf, smb, hml, rmw, cma, rf, umd
        from ff.fivefactors_daily
        where date >= '2005-01-01' and date <= '2026-03-31'
