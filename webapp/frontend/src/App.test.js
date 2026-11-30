import { render, screen } from "@testing-library/react";
import App from "./App";

beforeEach(() => {
  global.fetch = jest.fn(() => Promise.reject(new Error("offline")));
});

test("renders the MotorDiag shell", () => {
  render(<App />);
  expect(screen.getAllByText(/MotorDiag/i).length).toBeGreaterThan(0);
});
