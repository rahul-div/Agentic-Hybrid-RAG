## 2.423 Lotsize Eoh Sweep

If the option value is True , the final sweep up to remove Excess on-hand is performed.

Default:

True

Note : The excess is the current on-hand profile on a buffer (after the lotsize downsweep step) minus the non-lotsized LP on-hand profile on the buffer. If the non-lotsized LP on-hand profile already had an excess (for any reason, such as a later fixed flow (inventory) or due to resource minimum utilization, and so on), it is assumed that after lot-sizing, this is not really an excess and it is not a candidate to get cleaned up. This can lead to limitations in LP lot-sizing wherein an excess that actually could have been cleaned up, is not considered as an excess (and not cleaned up) since it is compared to a non-lotsized LP excess which might not be cleanable.

