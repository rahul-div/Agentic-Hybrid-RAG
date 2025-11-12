## 0.1103 Define a purchase order

To introduce purchase orders into ESP, import purchase orders from an external system or add appropriate values to the PurchOrder table. The purchase orders are inputs to the Calculate Master Plan or Generate Master Plan process that generates a supply plan to meet demand.

Data is imported into ESP through a batch process. See the Supply Chain Planning and Optimization Installation/Administration Guide .

Deep Tree, MAP, LPOpt, SPARQ

All solvers consider purchase orders as material supply on PurchOrder:DueDate.

