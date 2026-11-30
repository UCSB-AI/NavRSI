ARG BASE_IMAGE=clawbench-base
FROM node:22.14.0-bookworm-slim AS node
FROM ${BASE_IMAGE}
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && npm install --prefix /opt/utility-mcp @playwright/mcp@0.0.79 --omit=dev
# No agent is installed here. The trusted host loop drives MCP through docker exec.
