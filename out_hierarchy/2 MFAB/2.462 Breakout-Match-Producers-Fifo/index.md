## 2.462 Breakout Match Producers Fifo

This option determines how the producers are selected.

- l If the option value is 0, the producers are selected in the following sequence:
- o Earliest WIP arriving on the buffer
- o Any producer arriving on or immediately before the consumer event, moving in reverse chronological order (the latest producer before the consumer event)
- o If all earlier producers are exhausted, any future producer
- l If the option value is set to 1, the producers are selected in the following sequence:
- o Any producer (not necessarily WIP) arriving on or immediately before the consumer event, moving in reverse chronological order (the latest producer before the consumer)
- o If all earlier producers are exhausted, any future producer
- l If the option value is set to 2, the producers are selected in the first in first out (FIFO) order. The earliest producer arriving on the buffer is selected first.
- l If the option value is set to 3, the producers are selected in the following sequence:
- o WIP producers are pegged first
- o Pegging in FIFO order

Default value: 0

