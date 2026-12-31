import js from '@eslint/js';
import globals from 'globals';
import tseslint from 'typescript-eslint';

export default tseslint.config(
  {
    ignores: [
      'dist/**',
      'node_modules/**',
      'node-bench/**',
      'public/**',
      'results/**',
      'coverage/**',
    ],
  },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ['src/**/*.ts'],
    languageOptions: {
      globals: { ...globals.browser },
    },
    rules: {
      '@typescript-eslint/no-explicit-any': 'error',
      '@typescript-eslint/no-unused-vars': [
        'error',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_' },
      ],
      // `typeof import('onnxruntime-web')` in src/global.d.ts is intentional
      // (it types the UMD `ort` global from the official package).
      '@typescript-eslint/consistent-type-imports': ['error', { disallowTypeAnnotations: false }],
      'no-console': 'off',
    },
  },
  {
    files: ['*.config.ts', 'server.js'],
    languageOptions: {
      globals: { ...globals.node },
    },
  },
  {
    files: ['tools/*.mjs'],
    languageOptions: {
      // Node scripts that also run browser-side eval (page.evaluate / executeScript).
      globals: { ...globals.node, ...globals.browser },
    },
  },
);
