const { defineConfig } = require('@vue/cli-service')
module.exports = defineConfig({ 
  transpileDependencies: true,
  devServer: {
    proxy: {
      '/api/question': {
        target: 'http://localhost:8001',
        changeOrigin: true,
        secure: false,
        pathRewrite: {
          '^/api/question': '/api'
        }
      },
      '/api/knowledge': {
        target: 'http://localhost:8002',
        changeOrigin: true,
        secure: false,
        pathRewrite: {
          '^/api/knowledge': '/api'
        }
      },
      '/api/math': {
        target: 'http://localhost:8003',
        changeOrigin: true,
        secure: false,
        pathRewrite: {
          '^/api/math': '/api'
        }
      },
      '/api/judge': {
        target: 'http://localhost:8004',
        changeOrigin: true,
        secure: false,
        pathRewrite: {
          '^/api/judge': '/api'
        }
      }
    }
  }
})
