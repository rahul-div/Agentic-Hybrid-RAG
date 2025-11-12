## 2.1534 Step P: Restore failed loads that can not be resolved

At this point in the algorithm, all valid transportation modes for this source/destination combination have been processed. If any of the transportation modes still have recommended shipments in their failed list (implying that these recommended shipments can not be loaded on alternate transmodes), the algorithm creates partial loads with these shipments on the primary transportation modes.

To create partial loads, the algorithm runs the logic of Steps G (Build Loads) and H (Loads Okay?), using the recommended shipments that still remain on the failed list for that transportation mode. If the loads created do not meet the load satisfaction criteria (which they do not), the system generates exceptions corresponding to these partial loads. You can then resolve these exceptions by reviewing the partial loads.

