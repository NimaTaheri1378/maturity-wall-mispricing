select ticker, cusip, oftic, cname, statpers, measure, fiscalp, fpi,
               numest, numup, numdown, medest, meanest, stdev, highest, lowest,
               fpedats, actual, anndats_act
        from ibes.nstatsum_epsint
        where statpers >= '{year}-01-01'
          and statpers < '{next_year}-01-01'
          and measure = 'EPS'
