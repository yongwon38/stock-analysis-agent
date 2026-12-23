/** Public static site: the model performance page only. No API routes, no database, no secrets. */
const nextConfig = {
  output: "export",
  poweredByHeader: false,
  experimental: { externalDir: true }
};

export default nextConfig;
