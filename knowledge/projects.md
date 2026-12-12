# Side Projects

My code and side projects are on GitHub: https://github.com/eviva2000

## DevStash — AI-Assisted Developer Knowledge Hub

A platform for organizing and retrieving developer knowledge.

- A full-stack AI application that I built and deployed to production.
- The first version was built with Next.js, TypeScript, Prisma, PostgreSQL, Auth.js, Vitest, the OpenAI API and Vercel.
- I later rebuilt it with a React and TypeScript frontend and a Python FastAPI backend on PostgreSQL.
- I owned product planning, architecture, implementation, testing and production deployment, using a spec-driven, AI-assisted workflow.

## Wild Oasis — Customer Website and Management Website

A web-based booking application and an internal administration dashboard for
streamlining cabin reservations and daily management.

- Customer website: a booking flow with secure user authentication and reservation workflows, built with Next.js, React, NextAuth.js, Supabase and Tailwind CSS.
- Management website: an internal dashboard with dynamic filtering, mutations, server-side state synchronization and analytics charts, built with React, TanStack Query, Supabase, Tailwind CSS and Recharts.

## Harness Template — Starter Repo for AI-Assisted Development

A project template where an AI coding agent can work safely.

- The agent runs inside a Docker dev container with a network allowlist.
- Automatic lint, type-check and test gates run before every commit.
- I set up CI with a self-test that creates a fresh copy of the template and verifies it on every pull request.

## My Digital Twin

This website: an AI digital twin that answers questions about my career. It is
built in Python with Gradio and the OpenAI API, uses tool calling, and answers
from a retrieval-augmented (RAG) knowledge base of my own documents.
