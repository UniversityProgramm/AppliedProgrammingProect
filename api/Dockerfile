FROM golang:1.27.4 AS build
WORKDIR /src
COPY api/go.mod api/go.sum ./
RUN go mod download
COPY api/*.go ./
RUN CGO_ENABLED=0 go build -o /out/api .

FROM debian:bookworm-slim
COPY --from=build /out/api /usr/local/bin/api
CMD ["api"]
