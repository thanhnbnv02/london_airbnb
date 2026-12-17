# The website: built with Node, served by nginx, which also forwards three API calls
# (see nginx/default.conf.template). Build and run it with make build-web-local docker-run-web.

FROM node:26-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
# A failing test fails the image build.
RUN npm test && npm run build

# Runs as a non-root user and listens on 8080, Cloud Run's default.
FROM nginxinc/nginx-unprivileged:1.30-alpine
ENV PORT=8080 \
    NGINX_ENVSUBST_FILTER="^(API_URL|PORT)$"
COPY nginx/default.conf.template /etc/nginx/templates/default.conf.template
COPY nginx/api_proxy.conf nginx/security_headers.conf /etc/nginx/snippets/
COPY --chmod=0755 nginx/05-api-url.envsh /docker-entrypoint.d/05-api-url.envsh
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 8080
