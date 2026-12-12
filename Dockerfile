FROM python:3.11.2-slim-bullseye
WORKDIR /app
COPY batch_cadence batch_cadence
COPY tests tests
RUN test "$(python3 -V)" = "Python 3.11.2"
CMD ["python3", "-B", "-m", "unittest", "discover", "-s", "tests", "-v"]
