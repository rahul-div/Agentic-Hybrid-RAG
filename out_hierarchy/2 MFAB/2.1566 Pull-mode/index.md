## 2.1566 Pull mode

Select Pull mode to have Load Manager defer the shipment until the latest possible moment. With the Pull option, Load Manager sets the VehicleLoad:ArrivDate equal to the earliest Delivery Date (RecShip:DeliveryDate) of its component recommended shipments. With this option, the minimum number of recommended shipments is included in the load. The load contains only the shipment with the earliest SchedArrivDate; all other shipments remain at the source. VehicleLoad:ShipDate is set to the VehicleLoad:ArrivDate minus the (Network:TransLeadTime + Network:LoadTime).

