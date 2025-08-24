#python runtime
FROM python:3.10-slim

#set working directory
WORKDIR /app

# Copy files
COPY . /app

#Install Dependencies
RUN pip install --no-cache-dir flask scikit-learn joblib numpy

#Expose port 
EXPOSE 5000

# RUN THE APP
CMD ["python","app.py"]
