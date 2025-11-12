## 2.1532 Step N: Create a list of MustGo RecShips that failed to load

When the algorithm reaches this step, it has already determined that trying alternate (lower priority) transportation modes is a valid way of resolving failed loads on the current transportation mode. During this step, the system creates a list of MustGo recommended shipments that failed to load on this transportation load. Then it adds them to the pool of recommended shipments for the next transmode (in Step E). The algorithm then tries to build loads on the next transmode using these recommended shipments.

A failed list is maintained on each transportation mode that allows the use of alternate transportation modes as a resolution strategy. This failed list is updated whenever a recommended shipment on the failed list is successfully added to a load that meets the load satisfaction criteria of an alternate transportation mode. If the recommended shipment quantity on the failed list was fully added to a closed load on another transmode, that RecShip is removed from the failed list. Otherwise, the quantity on the failed list is reduced by the quantity that could successfully be loaded.

