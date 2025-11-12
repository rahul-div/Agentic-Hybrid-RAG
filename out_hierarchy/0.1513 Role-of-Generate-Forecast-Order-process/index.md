## 0.1513 Role of Generate Forecast Order process

The Generate Forecast Order process does the following when it is run in CTO mode:

- l For each CTOItem, creates a dummy customer order for each subordinate at the subordinate location
- l Ensures load on primary in case of alternate supply methods.
- l Creates a subordinate customer order and sets the value of FcstSw to 1.
- l Deletes the dummy customer orders at subordinate location

