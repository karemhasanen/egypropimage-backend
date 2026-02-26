FROM node:20-bullseye

WORKDIR /app

# Copy package files
COPY package*.json ./

# Install dependencies
RUN npm install

# Copy the rest of the backend files (including the model folder)
COPY . .

EXPOSE 5000

CMD ["npm", "start"]
