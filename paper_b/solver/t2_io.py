import os, time

def replace(source, destination):
    for attempt in range(60):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(0.1)
