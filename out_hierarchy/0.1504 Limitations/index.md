## 0.1504 Limitations

- l Forecast at CCP SKUs cannot be fairshared and delayed, which means the forecast at CCP SKUs does not respect Slice Factor and MaxLateDur.
- l Excess supply created for forecast at CCP SKU due to lotsize, co-products, WIPs or any excess at downstream SKU to the CCP SKU, will result in CCP forecasts are not netted out.
- l Match Code functionality is not supported.

BOM PPLI

FG@PLI

EGPWH1 ConsumedQty

FGPDC1

EGPDC2

RBO NEEDDATE ASC

200

20000.

DD

200

ФРО

200*

CCPSW =0|

CCPPropagateSw=0

CCPSW =1

CCPPropagateSw=0

- l Calculate Rule-based priority must be defined in such a way that the highest priority is forecast plan at CCP SKUs and lowest priority is stock orders at CCP SKUs. The prioritization schemes that fall in between these two rules are supported. CCPSW=0 CCPPropagateSw=1

Col

150

2-Nov 3-Nov 4-Nov 5-Nov 6-Nov 7-Nov 8-Nov 9-Nov 10-Nov 11-Nov 12-Nov

150|

