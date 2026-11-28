import {
  describe,
  it,
  expect,
  vi,
  afterEach,
} from "vitest";

import {
  render,
  screen,
  fireEvent,
  waitFor,
  act,
} from "@testing-library/react";

import App from "./App";
// Restore mocked functions after each test
afterEach(() => {
  vi.unstubAllGlobals();
});

describe("ModelGuard AI Dashboard", () => {
  it("displays the application title", () => {
    // Arrange: render the React application
    render(<App />);

    // Act: find the application heading
    const title = screen.getByRole("heading", {
      name: "ModelGuard AI",
    });

    // Assert: verify that the heading exists
    expect(title).toBeInTheDocument();
  });

  it("displays an enabled comparison button", () => {
    // Arrange: render the React application
    render(<App />);

    // Act: find the comparison button
    const button = screen.getByRole("button", {
      name: "Compare Models",
    });

    // Assert: verify that the button is enabled
    expect(button).toBeEnabled();
  });

it("displays model results after clicking Compare Models", async () => {
  // Arrange: create a fake API response
  const mockData = {
    models: [
      {
        model: "Decision Tree",
        accuracy: 0.95,
        precision: 0.94,
        recall: 0.93,
        f1_score: 0.935,
      },
      {
        model: "Random Forest",
        accuracy: 0.97,
        precision: 0.96,
        recall: 0.95,
        f1_score: 0.955,
      },
      {
        model: "Logistic Regression",
        accuracy: 0.92,
        precision: 0.91,
        recall: 0.90,
        f1_score: 0.905,
      },
    ],
  };

  // Replace the real fetch function with a mock
  const fetchMock = vi.fn().mockResolvedValue({
    ok: true,
    json: async () => mockData,
  });

  vi.stubGlobal("fetch", fetchMock);

  // Arrange: render the React application
  render(<App />);

  // Act: simulate a user click
  fireEvent.click(
    screen.getByRole("button", { name: "Compare Models" })
  );

  // Assert: verify that the model cards appear
  expect(
    await screen.findByText("Decision Tree")
  ).toBeInTheDocument();

  expect(
    screen.getByText("Random Forest")
  ).toBeInTheDocument();

  expect(
    screen.getByText("Logistic Regression")
  ).toBeInTheDocument();

  // Assert: verify the correct API endpoint was called
  expect(fetchMock).toHaveBeenCalledWith(
    "http://127.0.0.1:8000/compare"
  );

  // Assert: verify that the returned accuracy is displayed
  expect(
    screen.getByText("Accuracy: 95.00%")
  ).toBeInTheDocument();
});

it("displays an error when the API is unavailable", async () => {
  // Arrange: simulate a network failure
  const fetchMock = vi.fn().mockRejectedValue(
    new TypeError("Failed to fetch")
  );

  // Replace the real fetch function with the mock
  vi.stubGlobal("fetch", fetchMock);

  // Render the React application
  render(<App />);

  // Act: simulate clicking the comparison button
  fireEvent.click(
    screen.getByRole("button", {
      name: "Compare Models",
    })
  );

  // Assert: verify that an error message appears
  const errorMessage = await screen.findByRole("alert");

  expect(errorMessage).toHaveTextContent("Failed to fetch");

  // Assert: verify that the button is enabled again
  expect(
    screen.getByRole("button", {
      name: "Compare Models",
    })
  ).toBeEnabled();

  // Assert: verify that no model results are displayed
  expect(
    screen.queryByText("Decision Tree")
  ).not.toBeInTheDocument();

  // Assert: verify that the API call was attempted
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

it("disables the button while models are loading", async () => {
  // Arrange: create a controllable asynchronous response
  let finishRequest;

  const pendingRequest = new Promise((resolve) => {
    finishRequest = resolve;
  });

  // Mock fetch without resolving the request immediately
  const fetchMock = vi.fn().mockReturnValue(pendingRequest);

  vi.stubGlobal("fetch", fetchMock);

  render(<App />);

  // Act: click the comparison button
  fireEvent.click(
    screen.getByRole("button", {
      name: "Compare Models",
    })
  );

  // Assert: the button is disabled while loading
  const loadingButton = screen.getByRole("button", {
    name: "Evaluating Models...",
  });

  expect(loadingButton).toBeDisabled();
  expect(fetchMock).toHaveBeenCalledTimes(1);

  
  // Complete the mocked API request
  await act(async () => {
    finishRequest({
      ok: true,
      json: async () => ({ models: [] }),
    });
  });

  // Verify that the button is enabled again
  await waitFor(() => {
    expect(
      screen.getByRole("button", {
        name: "Compare Models",
      })
    ).toBeEnabled();
  }); 
  }); // End of the loading state test

}); // End of the test suite
