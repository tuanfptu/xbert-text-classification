FROM ubuntu:latest

WORKDIR /app

RUN apt-get update && apt-get install -y openjdk-11-jre python3-pip python3-dev build-essential hdf5-tools libgl1 libgtk2.0-dev

COPY requirements.txt /app/

RUN pip3 install -r requirements.txt

COPY . /app/

EXPOSE 8080

ENV NAME DEMO

CMD ["streamlit", "run", "./main.py"]