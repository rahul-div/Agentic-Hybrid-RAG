## 0.986 Stock order based safety stock planning

SPARQ imports the stock orders from the StockOrder table or creates the stock order plans. Stock orders are considered as demands and the planned demand quantity is available for other demands on the AvailDate of the stock order. If SPARQ is launched in the incremental planning mode then the Stock Order Plans are fetched from the StockOrderStatus table. To enable this method, set SAFETYSTOCKORDER\_SUPPORT property to true .

